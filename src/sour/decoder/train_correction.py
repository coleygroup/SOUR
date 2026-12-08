"""Post-training of the correction blocks on correction pairs (Eq. 10): ``sour-train-correction``."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset
from transformers import set_seed

from sour.decoder.correction import CorrectionPrompt, CorrectionTrainer, add_correction_blocks
from sour.decoder.data import pad_batch
from sour.decoder.model import load_decoder
from sour.decoder.tokenizer import load_tokenizer
from sour.decoder.train import run, training_arguments


class PairDataset(Dataset):
    """Random access to JSONL correction pairs through a byte-offset index."""

    def __init__(self, pattern: str):
        self.paths = sorted(glob.glob(pattern))
        if not self.paths:
            raise FileNotFoundError(f"no correction pairs match {pattern!r}")
        index = []
        for file_index, path in enumerate(self.paths):
            with open(path, "rb") as handle:
                offset = 0
                for line in handle:
                    if line.strip():
                        index.append((file_index, offset))
                    offset += len(line)
        self.index = np.asarray(index, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        file_index, offset = self.index[i]
        with open(self.paths[file_index], "rb") as handle:
            handle.seek(offset)
            return json.loads(handle.readline())


class CorrectionCollator:
    """Batch of pairs plus corrupted-feedback controls for the first half of the batch."""

    def __init__(self, tokenizer):
        self._prompt = CorrectionPrompt(tokenizer)
        self._pad = tokenizer.pad_token_id

    def __call__(self, records: list[dict]) -> dict[str, torch.Tensor]:
        batch = pad_batch([self._prompt.example(r) for r in records], self._pad)
        control = pad_batch([self._prompt.example(r, control=True) for r in records[: max(1, len(records) // 2)]],
                            self._pad)
        batch.update({f"control_{key}": value for key, value in control.items()})
        return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    set_seed(config["seed"])
    base = config["model"]["init"]
    tokenizer = load_tokenizer(base, feedback=True)
    model = add_correction_blocks(load_decoder(base, dtype=torch.float32).train(), len(tokenizer))
    trainer = CorrectionTrainer(
        model=model,
        args=training_arguments(config["training"], config["seed"]),
        train_dataset=PairDataset(config["data"]["pairs"]),
        data_collator=CorrectionCollator(tokenizer),
    )
    run(trainer, Path(config["training"]["output_dir"]), base)


if __name__ == "__main__":
    main()
