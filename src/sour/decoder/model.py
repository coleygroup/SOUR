"""SOUR decoder: a GPT-2 causal transformer over conditioning prefixes and SAFE tokens."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from sour.decoder.tokenizer import CONTEXT_LENGTH, tokenizer_file


def build_decoder(
    tokenizer: PreTrainedTokenizerFast,
    *,
    n_layer: int = 16,
    n_embd: int = 1024,
    n_head: int = 16,
    n_inner: int = 4096,
    dropout: float = 0.1,
) -> GPT2LMHeadModel:
    """Pre-LN GPT-2 with learned positions and tied input/output embeddings."""
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=CONTEXT_LENGTH,
        n_ctx=CONTEXT_LENGTH,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        n_inner=n_inner,
        activation_function="gelu_new",
        resid_pdrop=dropout,
        embd_pdrop=dropout,
        attn_pdrop=dropout,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=True,
    )
    return GPT2LMHeadModel(config)


def load_decoder(path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype | None = None):
    """Load any SOUR decoder checkpoint directory (pretrained, mid-trained or with correction blocks)."""
    device = torch.device(device)
    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = GPT2LMHeadModel.from_pretrained(path, torch_dtype=dtype, local_files_only=True)
    return model.to(device).eval()


def save_decoder(model: GPT2LMHeadModel, output_dir: str | Path, tokenizer_source: str | Path) -> None:
    """Write ``config.json``, ``generation_config.json``, ``model.safetensors`` and ``tokenizer.json``."""
    output_dir = Path(output_dir)
    model.save_pretrained(output_dir, safe_serialization=True)
    target = output_dir / "tokenizer.json"
    source = tokenizer_file(tokenizer_source)
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
