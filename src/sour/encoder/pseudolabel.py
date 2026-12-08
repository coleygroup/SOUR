"""Phase 2 pseudo-labels: equal reciprocal-rank fusion and a fingerprint medoid.

For each test query ``i``:

* ``R`` holds the top ``depth`` structures of the spectral retrieval (Eq. 2);
* ``F`` holds the top ``depth`` structures in the same mass window ranked by
  soft Tanimoto between the Phase 1 probabilities ``E1(y_i)`` and ``z(x)`` (Eq. 5);
* candidates are fused by ``1/(kappa + r_spec) + 1/(kappa + r_fp)`` (a missing
  list contributes 0), and the label is the medoid of the top ``K_med`` fused
  candidates with a ``eta / k`` bonus for fused rank ``k`` (Eq. 12).

The output is a copy of the real test cache restricted to queries with at least
one candidate, whose ``fingerprints.npy`` holds the medoid labels.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch

from mist.data.input_signal import SpectrumOnlyDataset
from mist.data.simulation_utils import write_json_atomic
from mist.data.training_sources import FINGERPRINT_CONTRACT
from sour.chemistry import soft_tanimoto
from sour.encoder.library import Library, encode_ids
from sour.encoder.neighbors import unpack_bits
from sour.encoder.retrieval import rank_candidates, read_rankings

INPUT_ARRAYS = ("form_vec", "ion_vec", "intens", "peak_type", "lengths", "instruments")
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


@lru_cache(maxsize=3)
def _shard_fingerprints(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return handle["fingerprint"][:]


def fingerprint_ranking(
    library: Library, probabilities: np.ndarray, center: float, tolerance: float, depth: int, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. 5: top ``depth`` window structures by soft Tanimoto to the predicted fingerprint."""

    p = torch.from_numpy(np.asarray(probabilities, dtype=np.float32)).to(device)
    ids, scores = [], []
    for shard, start, end in library.window(center, tolerance):
        packed = _shard_fingerprints(library.paths[shard])[start:end]
        for begin in range(0, len(packed), 65_536):
            bits = unpack_bits(torch.from_numpy(packed[begin : begin + 65_536]).to(device))
            scores.append(soft_tanimoto(p, bits).cpu().numpy())
        ids.append(encode_ids(shard, np.arange(start, end)))
    if not ids:
        return np.empty(0, np.uint64), np.empty(0, np.float32)
    return rank_candidates(np.concatenate(ids), np.concatenate(scores), depth)


def reciprocal_rank_fusion(rankings: list[np.ndarray], kappa: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Equal RRF over ranked id lists; fused score descending, id ascending."""

    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, candidate in enumerate(np.asarray(ranking, dtype=np.uint64).tolist(), start=1):
            fused[candidate] = fused.get(candidate, 0.0) + 1.0 / (kappa + rank)
    ids = np.fromiter(fused, dtype=np.uint64, count=len(fused))
    scores = np.fromiter(fused.values(), dtype=np.float64, count=len(fused))
    order = np.lexsort((ids, -scores))
    return ids[order], scores[order]


def medoid_index(packed: np.ndarray, eta: float = 0.02) -> int:
    """Eq. 12: argmax_k mean_{k' != k} T(z_k, z_k') + eta / k over fused ranks k = 1..K."""

    packed = np.asarray(packed, dtype=np.uint8)
    count = len(packed)
    intersection = POPCOUNT[packed[:, None, :] & packed[None, :, :]].sum(-1)
    union = POPCOUNT[packed[:, None, :] | packed[None, :, :]].sum(-1)
    similarity = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    np.fill_diagonal(similarity, 0.0)
    score = similarity.sum(1) / max(count - 1, 1) + eta / np.arange(1, count + 1)
    return int(np.argmax(score))


def write_cache(test_cache: Path, output: Path, rows: np.ndarray, labels: np.ndarray, dataset_name: str) -> None:
    """Copy the selected test inputs with pseudo-label fingerprints into a compact cache."""

    spectra = SpectrumOnlyDataset(test_cache)
    part = output / "part_00000"
    part.mkdir(parents=True, exist_ok=True)
    selected = [spectra[int(row)] for row in rows]
    for name in INPUT_ARRAYS:
        np.save(part / f"{name}.npy", np.stack([row[name] for row in selected]))
    np.save(part / "fingerprints.npy", labels.astype(np.uint8))
    np.save(part / "names.npy", spectra.names()[rows])
    write_json_atomic(
        output / "manifest.json",
        {
            "schema_version": 1,
            "kind": "real_spectrum",
            "dataset_name": dataset_name,
            "split": "test",
            "rows": len(rows),
            "max_peaks": int(spectra.manifest["max_peaks"]),
            "fingerprint": FINGERPRINT_CONTRACT,
            "parts": [{"path": part.name, "rows": len(rows)}],
            "source_contract": {
                "schema_version": 1,
                "source_type": "pseudolabel",
                "dataset_name": dataset_name,
                "split": "test",
                "conditioning": {"kind": "test_queries"},
            },
        },
    )


def build_pseudolabels(
    *, retrieval: Path, probabilities: Path, library: Library, test_cache: Path, tolerance: float,
    depth: int = 64, kappa: float = 60.0, medoid_size: int = 10, eta: float = 0.02, device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return test-cache rows with a label, their packed labels, and the chosen fused ranks."""

    names = SpectrumOnlyDataset(test_cache).names()
    ranking = read_rankings(retrieval)
    position = {name: i for i, name in enumerate(ranking["names"])}
    predicted = np.load(probabilities / "probabilities.npy", mmap_mode="r")
    predicted_row = {name: i for i, name in enumerate(np.load(probabilities / "spectrum_names.npy"))}
    order = sorted(range(len(names)), key=lambda i: ranking["centers"][position[names[i]]])
    rows, labels, ranks = [], [], []
    for done, row in enumerate(order, start=1):
        query = position[names[row]]
        begin, end = ranking["offsets"][query], ranking["offsets"][query + 1]
        spectral = ranking["candidate_ids"][begin:end][:depth]
        fingerprint, _ = fingerprint_ranking(
            library, predicted[predicted_row[names[row]]], ranking["centers"][query], tolerance, depth, device
        )
        fused, _ = reciprocal_rank_fusion([spectral, fingerprint], kappa)
        if len(fused):
            top = fused[:medoid_size]
            chosen = medoid_index(library.read(top, "fingerprint"), eta)
            rows.append(row)
            labels.append(library.read(top[chosen : chosen + 1], "fingerprint")[0])
            ranks.append(chosen + 1)
        if done % 1000 == 0:
            print(f"queries {done:,}/{len(names):,}", flush=True)
    keep = np.argsort(rows)
    return np.asarray(rows)[keep], np.asarray(labels)[keep], np.asarray(ranks)[keep]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval", type=Path, required=True, help="sour-retrieve-queries output")
    parser.add_argument("--probabilities", type=Path, required=True,
                        help="mist-predict-fingerprints output (Phase 1 EMA)")
    parser.add_argument("--test-cache", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=Path("data/pubchem/library"))
    parser.add_argument("--dataset-name", choices=("msg_all", "canopus_all"), required=True)
    parser.add_argument("--tolerance", type=float, required=True, help="0.01 (MSG), 0.1 (NPLIB1)")
    parser.add_argument("--depth", type=int, default=64)
    parser.add_argument("--kappa", type=float, default=60.0)
    parser.add_argument("--medoid-size", type=int, default=10)
    parser.add_argument("--eta", type=float, default=0.02)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    rows, labels, ranks = build_pseudolabels(
        retrieval=args.retrieval, probabilities=args.probabilities, library=Library(args.library),
        test_cache=args.test_cache, tolerance=args.tolerance, depth=args.depth, kappa=args.kappa,
        medoid_size=args.medoid_size, eta=args.eta, device=args.device,
    )
    write_cache(args.test_cache, args.output, rows, labels, args.dataset_name)
    histogram = np.bincount(ranks, minlength=args.medoid_size + 1)[1:].tolist()
    print(f"{len(rows):,} pseudo-labels; selected fused rank histogram {histogram}")


if __name__ == "__main__":
    main()
