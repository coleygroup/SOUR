"""SAFE tokenizer extended with fingerprint-bit, conditioning-marker and feedback tokens.

Vocabulary (ids are fixed by construction order):
    SAFE-GPT BPE | [CF] [ECFP] [SAFE] | <ecfp4_0000> ... <ecfp4_4095> | 308 feedback tokens (correction model only)
Conditioning prefix: ``[BOS] [CF] formula [ECFP] active bits (ascending) [SAFE]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from transformers import PreTrainedTokenizerFast

from sour.chemistry import FINGERPRINT_BITS

CONTEXT_LENGTH = 512
FORMULA_TOKEN, FINGERPRINT_TOKEN, SAFE_TOKEN = "[CF]", "[ECFP]", "[SAFE]"
MARKERS = (FORMULA_TOKEN, FINGERPRINT_TOKEN, SAFE_TOKEN)

# Feedback vocabulary of the correction model (11 + 256 + 17 + 8 + 8 + 8 = 308 tokens).
FEEDBACK_MARKERS = (
    "[CURRENT]", "[FEEDBACK]", "[FP_ADD]", "[FP_REMOVE]", "[EDIT]", "[KEEP]",
    "[MISSING]", "[PEAK]", "[NEXT]", "[ROUND]", "[CONFIDENCE]",
)
MAX_POSITIONS = 256
SCORE_BINS = 8
INTENSITY_BINS = 8
ROUND_BINS = 8
CONFIDENCE_BINS = 8


def bit_token(bit: int) -> str:
    return f"<ecfp4_{bit:04d}>"


def position_token(index: int) -> str:
    return f"<safe_pos_{index:03d}>"


def score_token(value: int) -> str:
    return f"<score_{'m' if value < 0 else 'p'}{abs(value):02d}>"


def intensity_token(value: int) -> str:
    return f"<intensity_{value:02d}>"


def round_token(value: int) -> str:
    return f"<round_{value:02d}>"


def confidence_token(value: int) -> str:
    return f"<confidence_{value:02d}>"


def feedback_tokens() -> list[str]:
    return [
        *FEEDBACK_MARKERS,
        *(position_token(i) for i in range(MAX_POSITIONS)),
        *(score_token(v) for v in range(-SCORE_BINS, SCORE_BINS + 1)),
        *(intensity_token(v) for v in range(INTENSITY_BINS)),
        *(round_token(v) for v in range(ROUND_BINS)),
        *(confidence_token(v) for v in range(CONFIDENCE_BINS)),
    ]


def tokenizer_file(source: str | Path) -> Path:
    """Resolve a SAFE-GPT ``tokenizer.json``: a file, a checkpoint directory, or a Hub model id."""
    path = Path(source)
    if path.is_file():
        return path
    if (path / "tokenizer.json").is_file():
        return path / "tokenizer.json"
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(str(source), "tokenizer.json"))


def load_tokenizer(source: str | Path, *, feedback: bool = False) -> PreTrainedTokenizerFast:
    """Rebuild the decoder tokenizer; SAFE's pre-tokenizer cannot be serialized, so added tokens are re-added."""
    from safe.tokenizer import SAFETokenizer

    tokenizer = SAFETokenizer.from_pretrained(str(tokenizer_file(source))).get_pretrained()
    added = [*MARKERS, *(bit_token(bit) for bit in range(FINGERPRINT_BITS))]
    tokenizer.add_special_tokens({"additional_special_tokens": added})
    if feedback:
        tokenizer.add_special_tokens(
            {"additional_special_tokens": feedback_tokens()}, replace_additional_special_tokens=False
        )
    tokenizer.model_max_length = CONTEXT_LENGTH
    tokenizer.padding_side = "right"
    return tokenizer


class PrefixBuilder:
    """Token ids for conditioning prefixes and SAFE text."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        self.tokenizer = tokenizer
        self.formula_id, self.fingerprint_id, self.safe_id = tokenizer.convert_tokens_to_ids(list(MARKERS))
        self.bit_ids = tokenizer.convert_tokens_to_ids([bit_token(bit) for bit in range(FINGERPRINT_BITS)])

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prefix(self, formula: str, bits: Sequence[int]) -> list[int]:
        return [
            self.tokenizer.bos_token_id,
            self.formula_id,
            *self.encode(formula),
            self.fingerprint_id,
            *(self.bit_ids[bit] for bit in sorted(set(int(b) for b in bits))),
            self.safe_id,
        ]

    def suppressed_ids(self) -> list[int]:
        """Special tokens that may never appear in a generated SAFE string (all but end-of-sequence)."""
        return [i for i in self.tokenizer.all_special_ids if i != self.tokenizer.eos_token_id]
