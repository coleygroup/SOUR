"""Eq. 1 training-neighbor retrieval: exact Morgan Tanimoto neighbors in PubChem.

An anchor is one labeled training structure and adduct (InChIKey-14, adduct),
carrying the modal fingerprint of its spectra and the modal instrument among
them. Each anchor fingerprint retrieves its ``k`` most similar library
molecules (Tanimoto descending, molecule id ascending). Neighbors are swept one
rank at a time across all anchors and deduplicated (:func:`neighbor_rounds`);
the plan in :mod:`sour.encoder.simulate` simulates them with the anchor's adduct
and instrument.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from mist.data.compact import CompactFeatureDataset
from mist.evaluate_scaled import _load_metadata
from mist.utils.chem_utils import ION_LST, instruments as MIST_INSTRUMENTS
from sour.encoder.library import Library, encode_ids
from sour.glacier import glacier_instrument

TIE_BITS = 22


def load_anchors(train_cache: Path) -> dict[str, np.ndarray]:
    """One anchor per (structure, adduct) with modal fingerprint and instrument."""

    cache = CompactFeatureDataset(train_cache)
    rows = np.arange(len(cache))
    _, structures = _load_metadata(cache)
    fingerprints = cache.take_array("fingerprints", rows)
    lengths = cache.take_array("lengths", rows).astype(np.int64)
    adducts = cache.take_array("ion_vec", rows)[rows, lengths - 1]
    instruments = cache.take_array("instruments", rows)
    order = np.lexsort((adducts, structures))
    starts = np.flatnonzero(
        np.r_[True, (structures[order][1:] != structures[order][:-1]) | (adducts[order][1:] != adducts[order][:-1])]
    )
    anchors = {key: [] for key in ("structures", "adducts", "instruments", "fingerprints")}
    for members in np.split(order, starts[1:]):
        states, inverse, counts = np.unique(fingerprints[members], axis=0, return_inverse=True, return_counts=True)
        chosen = int(np.argmax(counts))
        modal = np.bincount(instruments[members][inverse.ravel() == chosen]).argmax()
        anchors["structures"].append(structures[members[0]])
        anchors["adducts"].append(ION_LST[int(adducts[members[0]])])
        anchors["instruments"].append(glacier_instrument(MIST_INSTRUMENTS[modal]))
        anchors["fingerprints"].append(states[chosen])
    return {key: np.asarray(values) for key, values in anchors.items()}


def unpack_bits(packed: torch.Tensor) -> torch.Tensor:
    """Little-endian packed ``[N, 512]`` uint8 fingerprints to ``[N, 4096]`` float32."""

    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(len(packed), -1).float()


def tanimoto_keys(intersection: torch.Tensor, union: torch.Tensor) -> torch.Tensor:
    """Integer keys ordered exactly like ``intersection / union``.

    Distinct ratios of counts <= 8192 differ by more than 2**-26, so flooring at
    2**-40 resolution keeps their order and maps equal ratios to equal keys.
    """

    return torch.floor(intersection.double() * 2.0**40 / union.double().clamp_min(1)).long()


def merge_topk(
    best_keys: torch.Tensor, best_ids: torch.Tensor, keys: torch.Tensor, ids: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge a running top-``k`` with a chunk whose ids all exceed the running ids.

    Ties are broken by position, which equals ascending molecule id: running
    entries come first in their own (already tie-broken) order, then the chunk.
    """

    all_keys = torch.cat((best_keys, keys), dim=1)
    all_ids = torch.cat((best_ids, ids.expand(len(keys), -1)), dim=1)
    position = torch.arange(all_keys.shape[1], device=keys.device)
    composite = (all_keys << TIE_BITS) | ((1 << TIE_BITS) - 1 - position)
    top = composite.topk(k, dim=1).indices
    return all_keys.gather(1, top), all_ids.gather(1, top)


def search(
    library: Library, fingerprints: np.ndarray, k: int, *, device: str, chunk_rows: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-``k`` Tanimoto neighbors of each fingerprint over the whole library."""

    queries = unpack_bits(torch.from_numpy(fingerprints).to(device))
    query_counts = queries.sum(1, keepdim=True)
    best_keys = torch.full((len(queries), k), -1, dtype=torch.long, device=device)
    best_ids = torch.full((len(queries), k), -1, dtype=torch.long, device=device)
    for shard, rows in library:
        with h5py.File(library.paths[shard], "r") as handle:
            packed = handle["fingerprint"][:]
        for start in range(0, rows, chunk_rows):
            bits = unpack_bits(torch.from_numpy(packed[start : start + chunk_rows]).to(device))
            intersection = queries @ bits.T
            union = query_counts + bits.sum(1)[None, :] - intersection
            ids = encode_ids(shard, np.arange(start, start + len(bits))).astype(np.int64)
            best_keys, best_ids = merge_topk(
                best_keys, best_ids, tanimoto_keys(intersection, union),
                torch.from_numpy(ids).to(device)[None, :], k,
            )
        print(f"library shard {shard} searched", flush=True)
    scores = (best_keys.double() / 2.0**40).float().cpu().numpy()
    return best_ids.cpu().numpy().astype(np.uint64), scores


def neighbor_rounds(neighbor_ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Sweep ranks 1..k across anchors; return unique ids and the round adding each."""

    seen: dict[int, int] = {}
    for rank in range(min(k, neighbor_ids.shape[1])):
        for molecule in neighbor_ids[:, rank].tolist():
            seen.setdefault(molecule, rank + 1)
    return np.fromiter(seen, dtype=np.uint64, count=len(seen)), np.fromiter(seen.values(), dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-cache", type=Path, required=True, help="e.g. data/compact/msg/train")
    parser.add_argument("--library", type=Path, default=Path("data/pubchem/library"))
    parser.add_argument("--k", type=int, required=True, help="70 (MSG), 291 (NPLIB1)")
    parser.add_argument("--output", type=Path, required=True, help="e.g. data/sour/msg/neighbors.npz")
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    anchors = load_anchors(args.train_cache)
    fingerprints, anchor_fingerprint = np.unique(anchors["fingerprints"], axis=0, return_inverse=True)
    ids, scores = search(Library(args.library), fingerprints, args.k, device=args.device, chunk_rows=args.chunk_rows)
    unique, rounds = neighbor_rounds(ids[anchor_fingerprint.ravel()], args.k)
    print(f"{len(anchors['structures']):,} anchors, {len(unique):,} unique neighbors "
          f"(round {args.k} adds {int(np.sum(rounds == args.k)):,})", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        anchor_structures=anchors["structures"],
        anchor_adducts=anchors["adducts"],
        anchor_instruments=anchors["instruments"],
        anchor_fingerprint=anchor_fingerprint.ravel(),
        neighbor_ids=ids,
        neighbor_scores=scores,
    )


if __name__ == "__main__":
    main()
