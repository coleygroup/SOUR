import numpy as np

from sour.decoder.feedback import atom_scores, match_peaks, smiles_atom_order


def test_one_to_one_matching_prefers_shared_intensity():
    observed_mz = np.array([100.0, 100.001, 150.0, 300.0])
    observed_int = np.array([1.0, 0.2, 0.5, 0.9])
    simulated_mz = np.array([100.0005, 150.0, 250.0])
    simulated_int = np.array([0.8, 1.0, 0.3])
    matches, unmatched_sim, unmatched_obs = match_peaks(observed_mz, observed_int, simulated_mz, simulated_int,
                                                        limit_mz=280.0)
    assert sorted(matches) == [(0, 0), (1, 2)]
    assert unmatched_sim == [2]
    assert unmatched_obs == [1]  # 300 Da lies in the precursor region


def test_atom_scores_toy_fragments():
    # 4 atoms; peak 0 (matched) covers atoms 0-1, peak 1 (unmatched) covers atoms 1-3
    fragments = np.array([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=bool)
    intensity = np.array([1.0, 0.5])
    scores = atom_scores(fragments, intensity, matched=[0], unmatched=[1])
    np.testing.assert_allclose(scores, [1.0, 0.5, -0.5, -0.5])
    assert np.max(np.abs(scores)) == 1.0


def test_smiles_atom_order():
    owner = smiles_atom_order("CC(=O)[NH3+]")
    assert owner[:2] == [0, 1]
    assert owner[2] == 2 and owner[3] == 2 and owner[4] == 2  # branch and bond belong to the next atom
    assert owner[5] == 2  # branch close belongs to the previous atom
    assert set(owner[6:]) == {3}
