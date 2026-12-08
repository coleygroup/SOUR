"""PubChem structure library sorted by neutral monoisotopic mass.

The library is built from PubChem ``CID-SMILES.gz`` in two passes:

1. ``standardize``: every SMILES is parsed with RDKit, reduced to its largest
   fragment, neutralized, stripped of stereochemistry and isotope labels, and
   kept only if GLACIER and MIST can represent it. Held-out structures are
   dropped by InChIKey connectivity (first 14 characters).
2. ``merge``: rows are bucketed by integer neutral mass, deduplicated by
   InChIKey-14 (lowest CID wins) and written as one HDF5 shard per bucket::

       library/mass_00345.h5
           mass         float64  neutral monoisotopic mass, sorted ascending
           inchikey     S27
           formula      str
           smiles       str      GLACIER-canonical SMILES
           cid          uint32
           fingerprint  uint8    [N, 512] packed 4096-bit Morgan r=2, little-endian

A molecule is addressed by ``(shard << 32) | row`` where ``shard`` is the
integer mass of its bucket, so a mass window touches at most a few shards and
is resolved by binary search.
"""

from __future__ import annotations

import argparse
import gzip
import multiprocessing as mp
from functools import lru_cache
from itertools import islice
from pathlib import Path

import h5py
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from mist.data.atlas import morgan4096_packed, parse_formula, AtlasFeatureError
from mist.data.random_pubchem import MAX_MIST_FORMULA_COUNT_EXCLUSIVE
from mist.data.simulation_utils import SimulationPlanError, normalize_glacier_smiles
from mist.utils.chem_utils import formula_mass
from sour.chemistry import load_exclusion

FIELDS = ("mass", "inchikey", "formula", "smiles", "cid", "fingerprint")
TEXT_FIELDS = ("formula", "smiles")

RDLogger.DisableLog("rdApp.*")
_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def encode_ids(shard: int, rows: np.ndarray) -> np.ndarray:
    return (np.uint64(shard) << np.uint64(32)) | np.asarray(rows, dtype=np.uint64)


def decode_ids(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(ids, dtype=np.uint64)
    return (ids >> np.uint64(32)).astype(np.int64), (ids & np.uint64(0xFFFFFFFF)).astype(np.int64)


def standardize(smiles: str) -> dict | None:
    """Return the standardized record of one PubChem SMILES, or None if unusable."""

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        mol = _UNCHARGER.uncharge(_LARGEST_FRAGMENT.choose(mol))
        Chem.RemoveStereochemistry(mol)
        for atom in mol.GetAtoms():
            atom.SetIsotope(0)
        radical = any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
        if radical or Chem.GetFormalCharge(mol) != 0:
            return None
        canonical = normalize_glacier_smiles(Chem.MolToSmiles(mol))
        mol = Chem.MolFromSmiles(canonical)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        if parse_formula(formula).max() >= MAX_MIST_FORMULA_COUNT_EXCLUSIVE:
            return None
        inchikey = Chem.MolToInchiKey(mol)
    except (SimulationPlanError, AtlasFeatureError, ValueError, RuntimeError):
        return None
    if len(inchikey) != 27:
        return None
    return {
        "smiles": canonical,
        "inchikey": inchikey,
        "formula": formula,
        "mass": formula_mass(formula),
        "fingerprint": morgan4096_packed(mol),
    }


def _standardize_lines(lines: list[str]) -> list[tuple]:
    output = []
    for line in lines:
        cid, _, smiles = line.rstrip("\n").partition("\t")
        record = standardize(smiles)
        if record is not None:
            output.append((int(cid), record))
    return output


def _read(handle: h5py.File, name: str, start: int, end: int) -> np.ndarray:
    if name in TEXT_FIELDS:
        return handle[name].asstr()[start:end]
    return handle[name][start:end]


def _write(handle: h5py.File, name: str, values) -> None:
    if name in TEXT_FIELDS:
        handle.create_dataset(name, data=list(values), dtype=h5py.string_dtype())
    else:
        handle.create_dataset(name, data=np.asarray(values))


def _write_chunk(path: Path, records: list[tuple]) -> None:
    records = sorted(records, key=lambda item: item[1]["mass"])
    columns = {name: [r[name] for _, r in records] for name in FIELDS if name != "cid"}
    columns["cid"] = np.asarray([cid for cid, _ in records], dtype=np.uint32)
    columns["inchikey"] = np.asarray(columns["inchikey"], dtype="S27")
    buckets = np.floor(np.asarray(columns["mass"])).astype(np.int64)
    edges = np.arange(int(buckets.min()), int(buckets.max()) + 2)
    with h5py.File(path, "w") as handle:
        for name in FIELDS:
            _write(handle, name, columns[name])
        handle["bucket_edges"] = edges
        handle["bucket_offsets"] = np.searchsorted(buckets, edges)


def standardize_pubchem(
    smiles_path: Path, exclude_path: Path, work: Path, *, workers: int, chunk_rows: int
) -> None:
    """Pass 1: standardize, filter, and write mass-sorted chunks of PubChem."""

    excluded = load_exclusion(exclude_path)
    work.mkdir(parents=True, exist_ok=True)
    buffer: list[tuple] = []
    chunk = 0
    with gzip.open(smiles_path, "rt") as handle, mp.Pool(workers) as pool:
        batches = iter(lambda: list(islice(handle, 10_000)), [])
        while group := list(islice(batches, 8 * workers)):
            for records in pool.map(_standardize_lines, group):
                buffer.extend(r for r in records if r[1]["inchikey"][:14] not in excluded)
            if len(buffer) >= chunk_rows:
                _write_chunk(work / f"chunk_{chunk:05d}.h5", buffer)
                print(f"chunk {chunk}: {len(buffer):,} molecules", flush=True)
                buffer, chunk = [], chunk + 1
    if buffer:
        _write_chunk(work / f"chunk_{chunk:05d}.h5", buffer)


def merge_chunks(work: Path, output: Path) -> None:
    """Pass 2: deduplicate by InChIKey-14 and write one shard per integer mass."""

    chunks = [h5py.File(path, "r") for path in sorted(work.glob("chunk_*.h5"))]
    output.mkdir(parents=True, exist_ok=True)
    low = min(int(c["bucket_edges"][0]) for c in chunks)
    high = max(int(c["bucket_edges"][-1]) for c in chunks)
    total = 0
    for bucket in range(low, high):
        parts = {name: [] for name in FIELDS}
        for handle in chunks:
            edges = handle["bucket_edges"][:]
            if not edges[0] <= bucket < edges[-1]:
                continue
            offsets = handle["bucket_offsets"]
            start, end = int(offsets[bucket - edges[0]]), int(offsets[bucket - edges[0] + 1])
            if start == end:
                continue
            for name in FIELDS:
                parts[name].append(_read(handle, name, start, end))
        if not parts["mass"]:
            continue
        columns = {name: np.concatenate(values) for name, values in parts.items()}
        connectivity = columns["inchikey"].astype("S14")
        first = np.lexsort((columns["cid"], connectivity))
        unique = first[np.concatenate(([True], connectivity[first][1:] != connectivity[first][:-1]))]
        keep = unique[np.lexsort((connectivity[unique], columns["mass"][unique]))]
        with h5py.File(output / f"mass_{bucket:05d}.h5", "w") as handle:
            for name in FIELDS:
                _write(handle, name, columns[name][keep])
        total += len(keep)
    for handle in chunks:
        handle.close()
    print(f"library: {total:,} molecules", flush=True)


@lru_cache(maxsize=64)
def _shard_masses(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return handle["mass"][:]


class Library:
    """Read-only access to the mass-sharded PubChem library."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.paths = {int(p.stem.split("_")[1]): p for p in sorted(self.root.glob("mass_*.h5"))}
        if not self.paths:
            raise FileNotFoundError(f"no library shards in {self.root}")

    def masses(self, shard: int) -> np.ndarray:
        return _shard_masses(self.paths[shard])

    def window(self, center: float, tolerance: float) -> list[tuple[int, int, int]]:
        """Return ``(shard, start, end)`` row ranges with ``|mass - center| <= tolerance``."""

        ranges = []
        for shard in range(int(np.floor(center - tolerance)), int(np.floor(center + tolerance)) + 1):
            if shard not in self.paths:
                continue
            masses = self.masses(shard)
            start = int(np.searchsorted(masses, center - tolerance, side="left"))
            end = int(np.searchsorted(masses, center + tolerance, side="right"))
            if end > start:
                ranges.append((shard, start, end))
        return ranges

    def window_ids(self, center: float, tolerance: float) -> np.ndarray:
        ranges = self.window(center, tolerance)
        if not ranges:
            return np.empty(0, dtype=np.uint64)
        return np.concatenate([encode_ids(s, np.arange(a, b)) for s, a, b in ranges])

    def read_range(self, shard: int, start: int, end: int, name: str) -> np.ndarray:
        with h5py.File(self.paths[shard], "r") as handle:
            return _read(handle, name, start, end)

    def read(self, ids: np.ndarray, name: str) -> np.ndarray:
        """Read one field for arbitrary molecule ids, preserving their order."""

        shards, rows = decode_ids(ids)
        pieces, positions = [], []
        for shard in np.unique(shards):
            where = np.flatnonzero(shards == shard)
            local = rows[where]
            low = int(local.min())
            pieces.append(self.read_range(int(shard), low, int(local.max()) + 1, name)[local - low])
            positions.append(where)
        if not pieces:
            return np.empty(0, dtype=object if name in TEXT_FIELDS else np.float64)
        output = np.empty((len(rows), *pieces[0].shape[1:]), dtype=pieces[0].dtype)
        for where, values in zip(positions, pieces):
            output[where] = values
        return output

    def __iter__(self):
        """Yield ``(shard, rows)`` for every shard in ascending id order."""

        for shard, path in sorted(self.paths.items()):
            with h5py.File(path, "r") as handle:
                yield shard, len(handle["mass"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smiles", type=Path, default=Path("data/pubchem/CID-SMILES.gz"))
    parser.add_argument("--exclude", type=Path, default=Path("data/exclude_inchikey.csv"))
    parser.add_argument("--work", type=Path, default=Path("data/pubchem/chunks"))
    parser.add_argument("--output", type=Path, default=Path("data/pubchem/library"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-rows", type=int, default=1_000_000)
    parser.add_argument("--step", choices=("all", "standardize", "merge"), default="all")
    args = parser.parse_args()
    if args.step in ("all", "standardize"):
        standardize_pubchem(args.smiles, args.exclude, args.work, workers=args.workers, chunk_rows=args.chunk_rows)
    if args.step in ("all", "merge"):
        merge_chunks(args.work, args.output)


if __name__ == "__main__":
    main()
