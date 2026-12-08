import numpy as np
import torch

from sour.encoder.retrieval import bin_observed, bin_predictions, cosine_scores, rank_candidates


def dense(mz, intensity, upper, num_bins):
    vector = np.zeros(num_bins)
    for m, i in zip(mz, intensity):
        if m < upper:
            vector[int(np.floor(m / 0.1))] = max(vector[int(np.floor(m / 0.1))], i)
    return vector


def test_observed_binning_max_pools_and_removes_precursor():
    vector, cutoff = bin_observed(
        np.array([50.01, 50.04, 80.0, 99.5, 100.0]), np.array([0.5, 1.0, 0.3, 0.9, 1.0]),
        precursor_mz=100.0, num_bins=1100,
    )
    assert cutoff == 990
    expected = dense([50.01, 50.04, 80.0], [0.5, 1.0, 0.3], 99.0, 1100)
    assert np.allclose(vector, expected / np.linalg.norm(expected))


def test_precursor_only_spectrum_keeps_precursor():
    vector, cutoff = bin_observed(np.array([100.0]), np.array([1.0]), precursor_mz=100.0, num_bins=1100)
    assert cutoff == 1100 and vector[1000] == 1.0


def test_cosine_matches_numpy_reference():
    num_bins = 1100
    queries = [([50.0, 70.0, 95.0], [1.0, 0.5, 0.2], 100.0), ([30.0, 60.0], [0.4, 1.0], 62.0)]
    observed, cutoffs = zip(*(bin_observed(np.array(m), np.array(i), p, num_bins) for m, i, p in queries))
    predictions = [
        np.array([[50.02, 0.7], [50.08, 0.9], [95.0, 0.1], [99.5, 5.0]]),
        np.array([[30.0, 1.0], [60.05, 1.0], [61.5, 3.0]]),
        np.zeros((0, 2)),
    ]
    scores = cosine_scores(
        bin_predictions(predictions, num_bins, "cpu"),
        torch.from_numpy(np.stack(observed)), torch.tensor(cutoffs),
    ).numpy()
    for p, prediction in enumerate(predictions):
        for q, (mz, intensity, precursor) in enumerate(queries):
            a = dense(mz, intensity, precursor - 1.0, num_bins)
            b = dense(prediction[:, 0], prediction[:, 1], precursor - 1.0, num_bins)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            assert np.isclose(scores[p, q], a @ b / norm if norm else 0.0, atol=1e-6)


def test_rank_candidates_breaks_ties_by_id():
    ids = np.array([9, 3, 5, 7], dtype=np.uint64)
    top, scores = rank_candidates(ids, np.array([0.5, 0.9, 0.5, 0.1], dtype=np.float32), 3)
    assert top.tolist() == [3, 5, 9] and scores.tolist() == [np.float32(0.9), 0.5, 0.5]
