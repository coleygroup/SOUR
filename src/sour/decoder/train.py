"""Decoder pre-training (Eq. 7) and mid-training on perturbed fingerprints (Eq. 9): ``sour-train-decoder``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from sour.decoder.data import IGNORE, PrefixLMCollator, SAFEStream
from sour.decoder.error_model import ErrorModel, Perturber
from sour.decoder.model import build_decoder, load_decoder, save_decoder
from sour.decoder.tokenizer import load_tokenizer


def token_nll(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token next-token NLL and the mask of supervised positions."""
    labels = labels[:, 1:]
    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)).float(), labels.reshape(-1), ignore_index=IGNORE, reduction="none"
    ).view_as(labels)
    return loss, labels.ne(IGNORE)


def global_token_mean(loss_sum: torch.Tensor, count: int | torch.Tensor | None, local: torch.Tensor) -> torch.Tensor:
    """Normalize by the supervised-token count of the whole accumulation window across all ranks.

    DDP averages gradients over ranks, hence the factor world_size.
    """
    if count is None:
        return loss_sum / local.sum().clamp_min(1)
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    return loss_sum * world / torch.as_tensor(count, device=loss_sum.device, dtype=loss_sum.dtype).clamp_min(1)


class PrefixLMTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss, mask = token_nll(outputs.logits, labels)
        loss = global_token_mean(loss[mask].sum(), num_items_in_batch, mask)
        return (loss, outputs) if return_outputs else loss


def training_arguments(config: dict, seed: int) -> TrainingArguments:
    """``TrainingArguments`` with gradient accumulation derived from ``global_batch_size`` and the world size."""
    config = dict(config)
    global_batch_size = config.pop("global_batch_size")
    microbatch = config["per_device_train_batch_size"] * int(os.environ.get("WORLD_SIZE", 1))
    accumulation, remainder = divmod(global_batch_size, microbatch)
    if accumulation < 1 or remainder:
        raise ValueError(
            f"global_batch_size={global_batch_size} must be a multiple of per_device_train_batch_size "
            f"times the world size ({microbatch})"
        )
    settings = {
        "remove_unused_columns": False,
        "ddp_find_unused_parameters": False,
        "average_tokens_across_devices": True,
        "accelerator_config": {"dispatch_batches": False},
        "save_safetensors": True,
        "report_to": "none",
        "seed": seed,
        **config,
        "gradient_accumulation_steps": accumulation,
    }
    return TrainingArguments(**settings)


def run(trainer: Trainer, output_dir: Path, tokenizer_source: str) -> None:
    resume = get_last_checkpoint(output_dir) if output_dir.is_dir() else None
    trainer.train(resume_from_checkpoint=resume)
    if trainer.is_world_process_zero():
        save_decoder(trainer.model, output_dir, tokenizer_source)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    set_seed(config["seed"])
    tokenizer_source = config["tokenizer"]
    tokenizer = load_tokenizer(tokenizer_source)
    model_config = config["model"]
    if "init" in model_config:
        model = load_decoder(model_config["init"], dtype=torch.float32).train()
    else:
        model = build_decoder(tokenizer, **model_config)
    perturbation = config.get("perturbation")
    perturber = None
    if perturbation:
        source = perturbation["error_model"]  # "msg" / "canopus" (packaged) or a fitted .npz
        error_model = ErrorModel.packaged(source) if source in ("msg", "canopus") else ErrorModel.load(source)
        perturber = Perturber(error_model, rho=perturbation["rho"])
    data = config["data"]
    dataset = SAFEStream(data["train_files"], seed=config["seed"],
                         buffer_size=data.get("shuffle_buffer", 10_000))
    output_dir = Path(config["training"]["output_dir"])
    trainer = PrefixLMTrainer(
        model=model,
        args=training_arguments(config["training"], config["seed"]),
        train_dataset=dataset,
        data_collator=PrefixLMCollator(tokenizer, perturber),
    )
    run(trainer, output_dir, tokenizer_source)


if __name__ == "__main__":
    main()
