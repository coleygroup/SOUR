"""SOUR decoder with correction blocks (Section 4.3, Appendix C.2).

The mid-trained decoder phi is frozen; psi adds two transformer blocks on top (output residual projections
zero-initialized, so the extended model initially equals phi) and 308 feedback-token embeddings. Prompt:

    [BOS][CF] F [ECFP] z^ [SAFE] x' [FEEDBACK][ROUND] <round> [EDIT] (<pos><score>)* [KEEP] (<pos><score>)*
    [MISSING] ([PEAK] subformula <intensity>)* [CONFIDENCE] <confidence> [NEXT]  ->  x [EOS]
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GPT2LMHeadModel
from transformers.models.gpt2.modeling_gpt2 import GPT2Block

from sour.decoder.feedback import Feedback
from sour.decoder.tokenizer import (
    CONTEXT_LENGTH,
    FEEDBACK_MARKERS,
    INTENSITY_BINS,
    ROUND_BINS,
    PrefixBuilder,
    confidence_token,
    feedback_tokens,
    intensity_token,
    position_token,
    round_token,
    score_token,
)
from sour.decoder.train import PrefixLMTrainer, global_token_mean, token_nll

CORRECTION_LAYERS = 2
MARGIN_WEIGHT = 0.25
MARGIN = 0.2


def add_correction_blocks(model: GPT2LMHeadModel, vocab_size: int, layers: int = CORRECTION_LAYERS) -> GPT2LMHeadModel:
    """Freeze phi, append ``layers`` zero-residual GPT-2 blocks and train only them and the new embedding rows."""
    base_layers = model.config.n_layer
    base_vocab = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(vocab_size)
    model.requires_grad_(False)
    for offset in range(layers):
        block = GPT2Block(model.config, layer_idx=base_layers + offset)
        for projection in (block.attn.c_proj, block.mlp.c_proj):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        model.transformer.h.append(block.requires_grad_(True))
    model.config.n_layer = base_layers + layers
    model.config.correction = {
        "base_layers": base_layers,
        "correction_layers": layers,
        "base_vocab_size": base_vocab,
        "feedback_tokens": vocab_size - base_vocab,
    }
    embeddings = model.get_input_embeddings().weight
    embeddings.requires_grad_(True)
    # Rows of phi stay fixed: their gradient is zeroed (tied input/output embeddings, weight decay 0).
    embeddings.register_hook(lambda grad: torch.cat((torch.zeros_like(grad[:base_vocab]), grad[base_vocab:])))
    return model


class CorrectionPrompt:
    """Token ids of correction prompts for one tokenizer with feedback tokens."""

    def __init__(self, tokenizer):
        self.builder = PrefixBuilder(tokenizer)
        self.ids = dict(zip(FEEDBACK_MARKERS, tokenizer.convert_tokens_to_ids(list(FEEDBACK_MARKERS))))
        self.token = {name: i for name, i in zip(feedback_tokens(), tokenizer.convert_tokens_to_ids(feedback_tokens()))}

    def feedback_ids(self, feedback: Feedback, round_index: int) -> list[int]:
        ids = [self.ids["[FEEDBACK]"], self.ids["[ROUND]"], self.token[round_token(min(round_index, ROUND_BINS - 1))]]
        ids.append(self.ids["[EDIT]"])
        for position, score in feedback.edits:
            ids += [self.token[position_token(position)], self.token[score_token(score)]]
        ids.append(self.ids["[KEEP]"])
        for position, score in feedback.keeps:
            ids += [self.token[position_token(position)], self.token[score_token(score)]]
        ids.append(self.ids["[MISSING]"])
        for formula, intensity in feedback.missing:
            ids += [self.ids["[PEAK]"], *self.builder.encode(formula),
                    self.token[intensity_token(min(intensity, INTENSITY_BINS - 1))]]
        ids += [self.ids["[CONFIDENCE]"], self.token[confidence_token(feedback.confidence)], self.ids["[NEXT]"]]
        return ids

    def prompt(self, formula: str, bits: Sequence[int], current_safe: str, feedback: Feedback, round_index: int):
        return [*self.builder.prefix(formula, bits), *self.builder.encode(current_safe),
                *self.feedback_ids(feedback, round_index)]

    def example(self, record: dict, control: bool = False):
        """``(input_ids, labels)`` for a correction pair; ``None`` beyond the context."""
        feedback = Feedback.from_dict(record["feedback"])
        prompt = self.prompt(record["formula"], record["bits"], record["current_safe"],
                             feedback.control() if control else feedback, record["round"])
        target = [*self.builder.encode(record["target_safe"]), self.builder.tokenizer.eos_token_id]
        if len(prompt) + len(target) > CONTEXT_LENGTH:
            return None
        return [*prompt, *target], [-100] * len(prompt) + target


def sequence_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    loss, mask = token_nll(logits, labels)
    return (loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


class CorrectionTrainer(PrefixLMTrainer):
    """L_post = L_corr + 0.25 E[softplus(0.2 + n+ - n-)] over the first half of each batch."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        control_ids = inputs.pop("control_input_ids")
        control_mask = inputs.pop("control_attention_mask")
        control_labels = inputs.pop("control_labels")
        outputs = model(**inputs)
        loss, mask = token_nll(outputs.logits, labels)
        loss = global_token_mean(loss[mask].sum(), num_items_in_batch, mask)
        positive = sequence_nll(outputs.logits[: len(control_ids)], labels[: len(control_ids)])
        negative = sequence_nll(model(input_ids=control_ids, attention_mask=control_mask).logits, control_labels)
        loss = loss + MARGIN_WEIGHT * F.softplus(MARGIN + positive - negative).mean()
        return (loss, outputs) if return_outputs else loss
