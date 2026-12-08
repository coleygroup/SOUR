"""Eq. 2 query retrieval: neutral-mass window, GLACIER-simulated candidates, binned cosine.

Every library structure within ``tolerance`` Da of a query's neutral precursor
mass is simulated with GLACIER under the query's adduct, instrument and
collision energy, and ranked by the cosine similarity between max-pooled
0.1-Da binned spectra after removing the precursor region (peaks within 1 Da
of the precursor m/z and above). Queries are the rows of the real test cache,
split into ``--num-shards`` contiguous shards (e.g. a job array); shard ``i``
writes ``shard_iiii.npz`` with ragged, ranked candidate lists.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from mist.data.input_signal import SpectrumOnlyDataset
from sour.encoder.library import Library
from sour.glacier import Condition, predict
from sour.spectra import Query, SpectrumSource

BIN_WIDTH = 0.1
PRECURSOR_MARGIN = 1.0


def precursor_cutoff(precursor_mz: float, bin_width: float = BIN_WIDTH) -> int:
    """First bin of the removed precursor region."""

    return int(math.floor((precursor_mz - PRECURSOR_MARGIN) / bin_width))


def bin_observed(
    mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, num_bins: int,
    bin_width: float = BIN_WIDTH,
) -> tuple[np.ndarray, int]:
    """Max-pooled, unit-norm binned query spectrum and its precursor cutoff bin.

    A spectrum without fragment peaks below the precursor region keeps all bins.
    """

    bins = np.floor(np.asarray(mz) / bin_width).astype(np.int64)
    keep = (np.asarray(intensity) > 0) & (bins >= 0) & (bins < num_bins)
    cutoff = min(precursor_cutoff(precursor_mz, bin_width), num_bins)
    if not np.any(keep & (bins < cutoff)):
        cutoff = num_bins
    keep &= bins < cutoff
    vector = np.zeros(num_bins, dtype=np.float32)
    np.maximum.at(vector, bins[keep], np.asarray(intensity, dtype=np.float32)[keep])
    norm = np.linalg.norm(vector)
    return (vector / norm if norm > 0 else vector), cutoff


def bin_predictions(
    spectra: list[np.ndarray], num_bins: int, device, bin_width: float = BIN_WIDTH
) -> torch.Tensor:
    """Max-pool ``[peaks, 2]`` (m/z, intensity) arrays into a ``[P, num_bins]`` tensor."""

    dense = torch.zeros((len(spectra), num_bins + 1), dtype=torch.float32, device=device)
    rows = [np.full(len(s), i) for i, s in enumerate(spectra)]
    if sum(map(len, rows)):
        peaks = torch.from_numpy(np.concatenate(spectra).astype(np.float32)).to(device)
        row = torch.from_numpy(np.concatenate(rows)).to(device)
        bins = torch.floor(peaks[:, 0].double() / bin_width).long().clamp(0, num_bins)
        flat = row * (num_bins + 1) + bins
        dense.view(-1).scatter_reduce_(0, flat, peaks[:, 1].clamp_min(0), reduce="amax")
    return dense[:, :num_bins]


def cosine_scores(predicted: torch.Tensor, observed: torch.Tensor, cutoffs: torch.Tensor) -> torch.Tensor:
    """``[P, Q]`` cosine between predictions truncated at each query's cutoff and queries.

    Observed spectra are unit-norm and already zero from their cutoff on, so only
    the prediction norm needs the per-query truncation (a prefix sum over bins).
    """

    dot = predicted @ observed.T
    energy = torch.cumsum(predicted.square(), dim=1)
    norm2 = energy[:, (cutoffs - 1).clamp_min(0)] * (cutoffs > 0)
    scores = torch.where(norm2 > 0, dot / norm2.clamp_min(1e-30).sqrt(), torch.zeros_like(dot))
    return scores.clamp(0.0, 1.0)


def rank_candidates(ids: np.ndarray, scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top ``k`` by score descending, molecule id ascending."""

    order = np.lexsort((ids, -scores))[:k]
    return ids[order], scores[order]


def _groups(queries: list[Query], library: Library, tolerance: float, max_edges: int):
    group, windows, edges = [], [], 0
    for index, query in enumerate(queries):
        ids = library.window_ids(query.neutral_mass, tolerance)
        group.append(index)
        windows.append(ids)
        edges += len(ids)
        if edges >= max_edges:
            yield group, windows
            group, windows, edges = [], [], 0
    if group:
        yield group, windows


def retrieve(
    queries: list[Query], peaks: list[np.ndarray], library: Library, model, *, tolerance: float, top_k: int,
    batch_size: int, device: str, max_edges: int = 1_000_000,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Ranked ``(candidate_ids, scores)`` for every query (Eq. 2); ``peaks`` are the observed ``[n, 2]`` spectra."""

    num_bins = int(max(q.precursor_mz for q in queries) / BIN_WIDTH) + 20
    binned = [bin_observed(p[:, 0], p[:, 1], q.precursor_mz, num_bins) for q, p in zip(queries, peaks)]
    observed = torch.from_numpy(np.stack([b[0] for b in binned])).to(device)
    cutoffs = torch.tensor([b[1] for b in binned], device=device)
    settings, setting_code = np.unique([q.setting for q in queries], return_inverse=True)
    results = []
    for group, windows in _groups(queries, library, tolerance, max_edges):
        local = np.repeat(np.arange(len(group)), [len(w) for w in windows])
        candidates = np.concatenate(windows) if windows else np.empty(0, np.uint64)
        pair_keys = np.column_stack((setting_code[np.asarray(group)][local], candidates))
        pairs, pair_of_edge = np.unique(pair_keys.astype(np.uint64), axis=0, return_inverse=True)
        pair_of_edge = pair_of_edge.ravel()
        smiles = library.read(pairs[:, 1], "smiles") if len(pairs) else []
        edge_order = np.argsort(pair_of_edge, kind="stable")
        bounds = np.searchsorted(pair_of_edge[edge_order], np.arange(0, len(pairs) + batch_size, batch_size))
        scores = np.full(len(candidates), np.nan, dtype=np.float32)
        for batch, start in enumerate(range(0, len(pairs), batch_size)):
            stop = min(len(pairs), start + batch_size)
            settings_batch = (settings[s].split("\t") for s in pairs[start:stop, 0])
            conditions = [Condition(a, i, float(e)) for a, i, e in settings_batch]
            predictions = predict(model, smiles[start:stop], conditions, device, fragments=False)
            failed = np.array([p is None for p in predictions])
            spectra = [np.zeros((0, 2)) if p is None else p.peaks for p in predictions]
            pair_scores = cosine_scores(
                bin_predictions(spectra, num_bins, device), observed[group], cutoffs[group]
            ).cpu().numpy()
            pair_scores[failed] = np.nan
            edges = edge_order[bounds[batch] : bounds[batch + 1]]
            scores[edges] = pair_scores[pair_of_edge[edges] - start, local[edges]]
        begin = 0
        for ids in windows:
            window_scores = scores[begin : begin + len(ids)]
            valid = ~np.isnan(window_scores)
            results.append(rank_candidates(ids[valid], window_scores[valid], top_k))
            begin += len(ids)
        print(f"queries {len(results):,}/{len(queries):,}: {len(pairs):,} simulations", flush=True)
    return results


def shard_queries(queries: list[Query], shard: int, num_shards: int) -> list[Query]:
    """Contiguous shard of queries ordered by setting and mass (shared simulations)."""

    order = sorted(range(len(queries)), key=lambda i: (queries[i].setting, queries[i].neutral_mass))
    return [queries[i] for i in np.array_split(np.asarray(order), num_shards)[shard]]


def write_shard(path: Path, queries: list[Query], results) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = [len(ids) for ids, _ in results]
    np.savez(
        path,
        names=np.asarray([q.name for q in queries]),
        adducts=np.asarray([q.adduct for q in queries]),
        instruments=np.asarray([q.instrument for q in queries]),
        energies=np.asarray([q.collision_energy for q in queries], dtype=np.float64),
        centers=np.asarray([q.neutral_mass for q in queries], dtype=np.float64),
        offsets=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        candidate_ids=np.concatenate([ids for ids, _ in results] + [np.empty(0, np.uint64)]),
        scores=np.concatenate([s for _, s in results] + [np.empty(0, np.float32)]),
    )


def read_rankings(root: Path) -> dict[str, np.ndarray]:
    """Concatenate all retrieval shards into one ragged ranking."""

    shards = [np.load(path) for path in sorted(Path(root).glob("shard_*.npz"))]
    if not shards:
        raise FileNotFoundError(f"no retrieval shards in {root}")
    output = {
        key: np.concatenate([shard[key] for shard in shards])
        for key in ("names", "adducts", "instruments", "energies", "centers", "candidate_ids", "scores")
    }
    counts = np.concatenate([np.diff(shard["offsets"]) for shard in shards])
    output["offsets"] = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="e.g. data/msg_all")
    parser.add_argument("--test-cache", type=Path, required=True, help="e.g. data/compact/msg/test")
    parser.add_argument("--library", type=Path, default=Path("data/pubchem/library"))
    parser.add_argument("--glacier", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, required=True, help="0.01 (MSG), 0.1 (NPLIB1)")
    parser.add_argument("--top-k", type=int, required=True, help="64 (MSG), 2048 (NPLIB1)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from mist.glacier.predict import load_glacier

    source = SpectrumSource(args.dataset_root)
    names = SpectrumOnlyDataset(args.test_cache).names()
    queries = shard_queries([source.query(name) for name in names], args.shard, args.num_shards)
    model = load_glacier(args.glacier, args.device)
    results = retrieve(
        queries, [source.peaks(q.name) for q in queries], Library(args.library), model,
        tolerance=args.tolerance, top_k=args.top_k,
        batch_size=args.batch_size, device=args.device,
    )
    write_shard(args.output / f"shard_{args.shard:04d}.npz", queries, results)


if __name__ == "__main__":
    main()
