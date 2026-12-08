import numpy as np

from sour.encoder.simulate import _sparse_rows, build_plan, subsample_rows
from sour.glacier import Simulation


def test_plan_deduplicates_molecule_adduct_instrument_energy():
    molecules = np.array([7, 7, 3, 7], dtype=np.uint64)
    adducts = np.array(["[M+H]+", "[M+H]+", "[M+Na]+", "[M+H]+"])
    instruments = np.array(["Orbitrap", "Orbitrap", "QTOF", "QTOF"])
    ids, setting_ids, settings = build_plan(molecules, adducts, instruments, (10.0, 20.0))
    rows = sorted(zip(ids.tolist(), (settings[s] for s in setting_ids)))
    assert rows == sorted(
        [(7, ("[M+H]+", "Orbitrap", e)) for e in (10.0, 20.0)]
        + [(7, ("[M+H]+", "QTOF", e)) for e in (10.0, 20.0)]
        + [(3, ("[M+Na]+", "QTOF", e)) for e in (10.0, 20.0)]
    )
    assert np.all(np.diff(ids.astype(np.int64)) >= 0)


def test_uniform_subsample():
    keep = subsample_rows(100, 30, seed=1)
    assert len(keep) == 30 and len(set(keep)) == 30 and np.all(np.diff(keep) > 0)
    assert subsample_rows(10, None, seed=1).tolist() == list(range(10))


def test_sparse_rows_keep_top_peaks_and_masks():
    frag = np.zeros((3, 70), dtype=bool)
    frag[0, [0, 65]] = True
    frag[2, 1] = True
    spec = np.array([[10.0, 0.1], [20.0, 0.9], [30.0, 0.5]], dtype=np.float32)
    masses, intensities, masks, counts = _sparse_rows([Simulation("C", spec[:, 0], spec[:, 1], frag), None], 2)
    assert counts.tolist() == [2, 1]
    assert masses[0].tolist() == [20.0, 30.0] and intensities[0].tolist() == [np.float32(0.9), 0.5]
    assert masks.shape == (2, 2, 2) and masks[0, 0].tolist() == [0, 0] and masks[0, 1].tolist() == [2, 0]
    assert np.isnan(masses[1, 0])
