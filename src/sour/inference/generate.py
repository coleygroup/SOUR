"""Beam-search decoding and SOUR-base candidate pools (Appendix C.3)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import LogitsProcessor, LogitsProcessorList

from sour.chemistry import inchikey14, molecular_formula, morgan_fingerprint, safe_to_smiles, soft_tanimoto
from sour.decoder.tokenizer import CONTEXT_LENGTH, PrefixBuilder


@dataclass
class Candidate:
    smiles: str
    inchikey14: str
    fingerprint: np.ndarray = field(repr=False)  # 4096-bit Morgan
    beam_rank: int                               # position in the beam output
    revised: bool = False
    parent_rank: int = -1                        # revisions: rank of the parent in the pool it was revised from
    score: float = float("nan")


class _Suppress(LogitsProcessor):
    def __init__(self, token_ids: list[int]):
        self.token_ids = token_ids

    def __call__(self, input_ids, scores):
        scores[:, self.token_ids] = -torch.inf
        return scores


class Decoder:
    """Deterministic beam search over SAFE strings for a batch of token prompts."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.builder = PrefixBuilder(tokenizer)
        self.processors = LogitsProcessorList([_Suppress(self.builder.suppressed_ids())])

    @torch.inference_mode()
    def beam_search(self, prompts: list[list[int]], num_beams: int, max_new_tokens: int) -> list[list[str]]:
        """``num_beams`` SAFE strings per prompt, in beam-score order."""
        pad = self.tokenizer.pad_token_id
        device = next(self.model.parameters()).device
        input_ids = pad_sequence([torch.tensor(p) for p in prompts], batch_first=True, padding_value=pad,
                                 padding_side="left").to(device)
        output = self.model.generate(
            input_ids=input_ids,
            attention_mask=input_ids.ne(pad).long(),
            do_sample=False,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            max_new_tokens=min(max_new_tokens, CONTEXT_LENGTH - input_ids.shape[1]),
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=pad,
            logits_processor=self.processors,
            use_cache=True,
        )
        texts = self.tokenizer.batch_decode(output[:, input_ids.shape[1]:], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        texts = [text.strip() for text in texts]
        return [texts[i * num_beams:(i + 1) * num_beams] for i in range(len(prompts))]


def parse_beams(safe_strings: list[str]) -> list[tuple[Candidate, str]]:
    """Valid, connectivity-deduplicated candidates with their formulas, in beam order."""
    seen, parsed = set(), []
    for rank, text in enumerate(safe_strings):
        smiles = safe_to_smiles(text)
        key = inchikey14(smiles) if smiles else None
        fingerprint = morgan_fingerprint(smiles) if key else None
        if fingerprint is None or key in seen:
            continue
        seen.add(key)
        parsed.append((Candidate(smiles, key, fingerprint, rank), molecular_formula(smiles)))
    return parsed


def base_pool(safe_strings: list[str], formula: str, probabilities: np.ndarray) -> list[Candidate]:
    """SOUR-base: formula-matching candidates (valid ones if none match), ranked by descending soft Tanimoto
    between the MIST^SOUR probabilities and the candidate fingerprint; ties keep beam order."""
    parsed = parse_beams(safe_strings)
    matching = [c for c, f in parsed if f == formula]
    pool = matching or [c for c, _ in parsed]
    for candidate in pool:
        candidate.score = float(soft_tanimoto(probabilities, candidate.fingerprint))
    return sorted(pool, key=lambda c: (-c.score, c.beam_rank))
