import numpy as np
import torch

from sour.chemistry import soft_tanimoto
from sour.encoder.pseudolabel import medoid_index, reciprocal_rank_fusion


def pack(rows):
    bits = np.zeros((len(rows), 4096), dtype=bool)
    for i, on in enumerate(rows):
        bits[i, list(on)] = True
    return np.packbits(bits, axis=1, bitorder="little")


def test_rrf_missing_list_contributes_zero_and_ties_break_by_id():
    ids, scores = reciprocal_rank_fusion([np.array([5, 7, 9], np.uint64), np.array([9, 3], np.uint64)], 60)
    assert ids.tolist() == [9, 5, 3, 7]
    assert np.isclose(scores[0], 1 / 63 + 1 / 61)
    assert np.isclose(scores[1], 1 / 61) and np.isclose(scores[2], 1 / 62) and np.isclose(scores[3], 1 / 62)
    ids, _ = reciprocal_rank_fusion([np.array([4, 2], np.uint64), np.array([2, 4], np.uint64)], 60)
    assert ids.tolist() == [2, 4]


def test_medoid_prefers_central_candidate():
    candidates = pack([{1, 2, 3}, {10, 11, 12, 13}, {10, 11, 12}, {10, 11, 13}])
    assert medoid_index(candidates, 0.02) == 1


def test_medoid_rank_bonus_breaks_ties_and_singletons():
    assert medoid_index(pack([{1, 2}, {1, 2}, {1, 2}]), 0.02) == 0
    assert medoid_index(pack([{1, 2}]), 0.02) == 0
    # Equal centrality: the eta/k bonus favors fused rank 1.
    candidates = pack([{1, 2}, {1, 2, 3}])
    assert medoid_index(candidates, 0.02) == 0


def test_soft_tanimoto():
    bits = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    probabilities = torch.tensor([0.5, 1.0, 0.25])
    expected = 1.5 / (1.75 + 2 - 1.5)
    assert torch.allclose(soft_tanimoto(probabilities, bits), torch.tensor([expected, 0.0]))
