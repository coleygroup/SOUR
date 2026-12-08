import h5py
import numpy as np

from sour.encoder.library import Library, decode_ids
from sour.encoder.neighbors import neighbor_rounds, search


def toy_library(tmp_path, rng):
    root = tmp_path / "library"
    root.mkdir()
    shards = {}
    for shard, rows in ((100, 37), (101, 50), (250, 13)):
        bits = rng.random((rows, 4096)) < rng.choice([0.002, 0.01], size=(rows, 1))
        bits[: rows // 3] = bits[0]  # identical fingerprints create exact ties
        packed = np.packbits(bits, axis=1, bitorder="little")
        with h5py.File(root / f"mass_{shard:05d}.h5", "w") as handle:
            handle["mass"] = shard + np.sort(rng.random(rows))
            handle["fingerprint"] = packed
        shards[shard] = bits
    return Library(root), shards


def test_search_is_exact_with_id_tie_break(tmp_path):
    rng = np.random.default_rng(0)
    library, shards = toy_library(tmp_path, rng)
    all_bits = np.concatenate([shards[s] for s in sorted(shards)])
    all_ids = np.concatenate(
        [(np.uint64(s) << np.uint64(32)) | np.arange(len(shards[s]), dtype=np.uint64) for s in sorted(shards)]
    )
    queries = np.concatenate([all_bits[[0, 40, 90]], rng.random((2, 4096)) < 0.01])
    ids, scores = search(library, np.packbits(queries, axis=1, bitorder="little"), 25, device="cpu", chunk_rows=16)
    for query, row_ids, row_scores in zip(queries, ids, scores):
        intersection = (all_bits & query).sum(1)
        union = (all_bits | query).sum(1)
        tanimoto = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
        order = np.lexsort((all_ids, -tanimoto))[:25]
        assert row_ids.tolist() == all_ids[order].tolist()
        assert np.allclose(row_scores, tanimoto[order], atol=1e-6)
    assert set(decode_ids(ids)[0].ravel()) <= set(shards)


def test_neighbor_rounds_sweep_ranks_and_deduplicate():
    nearest = np.array([[1, 2, 3], [2, 4, 5], [1, 4, 6]], dtype=np.uint64)
    unique, rounds = neighbor_rounds(nearest, 2)
    assert unique.tolist() == [1, 2, 4] and rounds.tolist() == [1, 1, 2]
    unique, rounds = neighbor_rounds(nearest, 3)
    assert unique.tolist() == [1, 2, 4, 3, 5, 6] and rounds.tolist() == [1, 1, 2, 3, 3, 3]
