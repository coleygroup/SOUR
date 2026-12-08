import math

import numpy as np

from sour.inference.generate import Candidate
from sour.inference.refine import Ranking, binned, new_revisions, rank_pool, spectral_distance


def candidate(key, bits, rank, parent=-1):
    fp = np.zeros(4096, dtype=np.uint8)
    fp[bits] = 1
    return Candidate(key, key, fp, rank, revised=parent >= 0, parent_rank=parent)


def test_jensen_shannon_distance():
    a = binned(np.array([50.0, 60.0, 200.0]), np.array([1.0, 1.0, 5.0]), precursor_mz=150.0, pool="max")
    assert len(a) == 2  # the 200 Da peak is in the precursor region
    assert spectral_distance(a, a) == 0.0
    assert math.isclose(spectral_distance(a, {10: 1.0}), 1.0)
    assert 0 < spectral_distance(a, {next(iter(a)): 1.0}) < 1


def test_eq16_ranking():
    conditioning = np.zeros(4096, dtype=np.uint8)
    conditioning[[1, 2, 3, 4]] = 1
    pool = [candidate("A", [1, 2], 0), candidate("B", [1, 2, 3, 4], 1)]
    revisions = [candidate("C", [1, 2, 3, 4], 0, parent=0), candidate("A", [1], 1, parent=0)]
    revisions = new_revisions(pool, revisions)
    assert [c.inchikey14 for c in revisions] == ["C"]
    ranking = Ranking(w_spec=0.5, w_fp=0.5, b_rev=-0.05, pool_size=50)
    ranked = rank_pool(pool, revisions, [0.2, 0.4, math.nan], conditioning, ranking)
    expected = {
        "A": 0 / 49 + 0.5 * 0.2 + 0.5 * 0.5,
        "B": 1 / 49 + 0.5 * 0.4 + 0.0,
        "C": (0 + 1 / 5) / 49 + 0.5 * 1.0 + 0.0 - 0.05,
    }
    for c in ranked:
        assert math.isclose(c.score, expected[c.inchikey14])
    assert [c.inchikey14 for c in ranked] == sorted(expected, key=expected.get)
    assert len(rank_pool(pool, revisions, [0.2, 0.4, 0.1], conditioning, Ranking(0.2, 2.0, 0.0, 2))) == 2
