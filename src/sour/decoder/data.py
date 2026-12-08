"""SAFE-GPT molecule corpora (D_mol, D_mid), streaming dataset and prefix-LM collator.

``python -m sour.decoder.data prepare`` builds D_mol from the downloaded SAFE-GPT parquet shards (train,
validation and test): it removes held-out InChIKey-14 connectivities, invalid conversions and sequences longer
than the 512-token context. ``python -m sour.decoder.data subsample`` draws the uniform D_mid subsample.
"""

from __future__ import annotations

import argparse
import glob
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import IterableDataset, get_worker_info

from sour.chemistry import (
    FINGERPRINT_BITS, active_bits, inchikey14, load_exclusion, mol_from_smiles, molecular_formula,
    morgan_fingerprint, smiles_to_safe,
)
from sour.decoder.tokenizer import CONTEXT_LENGTH, PrefixBuilder, load_tokenizer

IGNORE = -100


def molecule_record(smiles: str) -> tuple[str, list[int]] | None:
    """Formula and active 4096-bit Morgan bits of a structure; ``None`` if it cannot be featurized."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    fingerprint = morgan_fingerprint(mol)
    return molecular_formula(mol), active_bits(fingerprint)


def encode_example(builder: PrefixBuilder, smiles: str, safe: str, perturb=None):
    """``(input_ids, labels)``; only SAFE tokens and the end token are supervised. ``None`` beyond the context.

    ``perturb`` maps the true active bits to the conditioning bits (mid-training); the target is unchanged.
    """
    record = molecule_record(smiles)
    if record is None:
        return None
    formula, bits = record
    prefix = builder.prefix(formula, bits if perturb is None else perturb(bits))
    target = [*builder.encode(safe), builder.tokenizer.eos_token_id]
    if len(prefix) + len(target) > CONTEXT_LENGTH:
        return None
    return [*prefix, *target], [IGNORE] * len(prefix) + target


# ---------------------------------------------------------------- D_mol preparation

_WORKER: dict = {}


def _init_worker(tokenizer: str, exclusion: str) -> None:
    _WORKER["builder"] = PrefixBuilder(load_tokenizer(tokenizer))
    _WORKER["excluded"] = load_exclusion(exclusion)


def _filter_molecule(smiles: str) -> tuple[str, str] | None:
    mol = mol_from_smiles(smiles)
    key = inchikey14(mol) if mol is not None else None
    if key is None or key in _WORKER["excluded"]:
        return None
    safe = smiles_to_safe(smiles)
    if not safe or encode_example(_WORKER["builder"], smiles, safe) is None:
        return None
    return smiles, safe


def _prepare_shard(source: str, target: str) -> tuple[int, int]:
    table = pq.read_table(source, columns=["smiles"])
    kept = [row for smiles in table.column("smiles").to_pylist() if (row := _filter_molecule(smiles))]
    pq.write_table(pa.table({"smiles": [r[0] for r in kept], "safe": [r[1] for r in kept]}), target)
    return table.num_rows, len(kept)


def prepare(source_dir: Path, output_dir: Path, tokenizer: str, exclusion: Path, workers: int) -> None:
    sources = sorted(glob.glob(str(source_dir / "data" / "*" / "*.parquet")))
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [str(output_dir / f"{Path(s).parent.name}-{Path(s).name}") for s in sources]
    todo = [(s, t) for s, t in zip(sources, targets) if not Path(t).exists()]
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(tokenizer, str(exclusion))) as pool:
        for (source, _), (rows, kept) in zip(todo, pool.map(_prepare_shard, *zip(*todo))):
            print(f"{Path(source).name}: kept {kept:,} of {rows:,}", flush=True)


def subsample(source_dir: Path, output_dir: Path, size: int, seed: int) -> None:
    """Uniform sample of ``size`` molecules without replacement from all D_mol shards."""
    files = sorted(glob.glob(str(source_dir / "*.parquet")))
    counts = np.asarray([pq.ParquetFile(f).metadata.num_rows for f in files])
    rng = np.random.default_rng(seed)
    per_file = rng.multivariate_hypergeometric(counts, size)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, count, take in zip(files, counts, per_file):
        rows = np.sort(rng.choice(count, size=take, replace=False))
        table = pq.read_table(path).take(pa.array(rows))
        pq.write_table(table, output_dir / Path(path).name)
    print(f"sampled {size:,} of {counts.sum():,} molecules", flush=True)


# ---------------------------------------------------------------- training stream

class SAFEStream(IterableDataset):
    """Stream ``{smiles, safe}`` rows from parquet shards with per-epoch file shuffling and a shuffle buffer.

    Every distributed rank produces the same stream; the trainer assigns disjoint slices of it to ranks.
    """

    def __init__(self, pattern: str, seed: int = 42, buffer_size: int = 10_000, batch_rows: int = 4096):
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"no parquet shards match {pattern!r}")
        self.seed, self.buffer_size, self.batch_rows = seed, buffer_size, batch_rows
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _rows(self, files):
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(self.batch_rows, columns=["smiles", "safe"]):
                yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())

    def __iter__(self):
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = random.Random(self.seed + 1009 * self.epoch + worker_id)
        files = self.files[worker_id::workers]
        rng.shuffle(files)
        buffer = []
        for row in self._rows(files):
            if len(buffer) < self.buffer_size:
                buffer.append(row)
                continue
            index = rng.randrange(len(buffer))
            buffer[index], row = row, buffer[index]
            yield {"smiles": row[0], "safe": row[1]}
        rng.shuffle(buffer)
        for smiles, safe in buffer:
            yield {"smiles": smiles, "safe": safe}


def pad_batch(examples: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    input_ids = pad_sequence([torch.tensor(e[0]) for e in examples], batch_first=True, padding_value=pad_id)
    labels = pad_sequence([torch.tensor(e[1]) for e in examples], batch_first=True, padding_value=IGNORE)
    return {"input_ids": input_ids, "attention_mask": input_ids.ne(pad_id).long(), "labels": labels}


class PrefixLMCollator:
    """Encode molecules with their true (pre-training) or perturbed (mid-training) fingerprint prefix."""

    def __init__(self, tokenizer, perturber=None):
        self._builder = PrefixBuilder(tokenizer)
        self._pad = tokenizer.pad_token_id
        self.perturber = perturber
        self._rng = None

    def _perturb(self, bits: list[int]) -> list[int]:
        if self._rng is None:  # seeded per data-loader worker
            self._rng = np.random.default_rng(torch.initial_seed() % 2**63)
        z = np.zeros(FINGERPRINT_BITS, dtype=bool)
        z[bits] = True
        return np.flatnonzero(self.perturber(z, self._rng)).tolist()

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        perturb = self._perturb if self.perturber is not None else None
        examples = [e for row in rows if (e := encode_example(self._builder, row["smiles"], row["safe"], perturb))]
        if not examples:  # keeps distributed ranks in step if every row of a batch was rejected
            examples = [([self._builder.tokenizer.bos_token_id], [IGNORE])]
        return pad_batch(examples, self._pad)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="build D_mol from SAFE-GPT")
    command.add_argument("--source", type=Path, required=True, help="local datamol-io/safe-gpt dataset snapshot")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--tokenizer", default="datamol-io/safe-gpt")
    command.add_argument("--exclude", type=Path, default=Path("data/exclude_inchikey.csv"))
    command.add_argument("--workers", type=int, default=8)
    command = commands.add_parser("subsample", help="draw D_mid uniformly from D_mol")
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--size", type=int, default=100_000_000)
    command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output, args.tokenizer, args.exclude, args.workers)
    else:
        subsample(args.source, args.output, args.size, args.seed)


if __name__ == "__main__":
    main()
