import numpy as np

from sour.encoder.library import Library, _write_chunk, merge_chunks, standardize

SMILES = ["CCO", "OCC", "CC(=O)[O-].[Na+]", "C[C@H](N)C(=O)O", "c1ccccc1O", "CC(=O)O", "[2H]OC", "CO"]


def build_library(tmp_path) -> Library:
    records = [(cid, standardize(smiles)) for cid, smiles in enumerate(SMILES, start=1)]
    (tmp_path / "chunks").mkdir()
    _write_chunk(tmp_path / "chunks" / "chunk_00000.h5", records[:4])
    _write_chunk(tmp_path / "chunks" / "chunk_00001.h5", records[4:])
    merge_chunks(tmp_path / "chunks", tmp_path / "library")
    return Library(tmp_path / "library")


def test_standardize_neutral_parent_without_stereo():
    acetate = standardize("CC(=O)[O-].[Na+]")
    assert acetate["smiles"] == "CC(=O)O" and acetate["formula"] == "C2H4O2"
    alanine = standardize("C[C@H](N)C(=O)O")
    assert "@" not in alanine["smiles"] and alanine["inchikey"].startswith("QNAYBMKLOCPYGJ")
    assert abs(alanine["mass"] - 89.047678) < 1e-5
    assert alanine["fingerprint"].shape == (512,)
    assert standardize("[Pt]") is None and standardize("not a smiles") is None


def test_dedup_by_connectivity_and_mass_window(tmp_path):
    library = build_library(tmp_path)
    ethanol = library.window_ids(46.0419, 0.01)
    assert library.read(ethanol, "cid").tolist() == [1]
    acid = library.window_ids(60.021, 0.01)
    assert library.read(acid, "smiles").tolist() == ["CC(=O)O"]
    assert library.read(acid, "cid").tolist() == [3]
    methanol = library.window_ids(32.026, 0.01)
    assert library.read(methanol, "smiles").tolist() == ["CO"]
    everything = library.window_ids(60.0, 40.0)
    assert len(everything) == 5
    assert np.all(np.diff(library.read(everything, "mass")) >= 0)
    assert len(library.window_ids(500.0, 0.1)) == 0
