"""Real spectra and acquisition metadata of a MIST source dataset (``data/msg_all``, ``data/canopus_all``).

Spectrum names are compact-cache names: a source spectrum with a ``_collision <eV>`` suffix (MSG) or
``_collision nan`` (CANOPUS, collision energies merged).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from mist.data.featurizers import HDF5TextStore, merge_ms_spectrum
from mist.utils import chem_utils

from sour.glacier import glacier_instrument

MASS_FALLBACK_DA = 0.1  # use the formula mass when the parent mass disagrees by more than this


@dataclass(frozen=True)
class Query:
    name: str
    formula: str               # neutral molecular formula
    adduct: str
    instrument: str            # GLACIER instrument name
    collision_energy: float    # NaN when unknown or merged
    precursor_mz: float        # observed parent m/z, else formula mass + adduct
    neutral_mass: float        # parent m/z - adduct mass, else formula mass

    @property
    def setting(self) -> str:
        return f"{self.adduct}\t{self.instrument}\t{self.collision_energy:g}"


@dataclass
class Peaks:
    """Observed peaks; ``mz`` is the exact ion mass where a subformula is assigned, else the measured m/z, and
    ``formulas`` is empty for unassigned peaks."""

    mz: np.ndarray
    intensity: np.ndarray
    formulas: list[str]


def source_spectrum(name: str) -> str:
    return name.rpartition("_collision ")[0] or name


def _ms_header(text: str) -> tuple[float, set[float]]:
    """Parent mass and labeled collision energies of a SIRIUS ``.ms`` entry."""
    parent, energies = math.nan, set()
    for line in text.splitlines():
        if not line.startswith((">", "#")):
            continue
        key, _, value = line[1:].partition(" ")
        if key.lower() in ("parentmass", "pepmass"):
            parent = float(value.split()[0])
        elif key.lower() == "collision":
            try:
                energies.add(float(value.split()[0]))
            except (IndexError, ValueError):
                pass
    return parent, energies


def _ms_peaks(text: str) -> np.ndarray:
    peaks = [line.split()[:2] for line in text.splitlines()
             if line and not line.startswith((">", "#")) and len(line.split()) >= 2]
    return np.asarray(peaks, dtype=np.float64).reshape(-1, 2)


class SpectrumSource:
    """Labels and spectra of one dataset."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        labels = pd.read_csv(self.root / "labels.tsv", sep="\t", dtype=str, keep_default_na=False)
        self.labels = labels.set_index("spec")
        self.spectra = HDF5TextStore(self.root / "spec_files.hdf5")
        assignments = self.root / "subformulae" / "no_subform.hdf5"
        self.assignments = HDF5TextStore(assignments) if assignments.is_file() else None

    def _entry(self, name: str) -> str:
        return self.spectra.read(f"{source_spectrum(name)}.ms")

    def _table(self, name: str) -> dict | None:
        """Subformula table of a compact-cache name (``<spectrum>_collision <eV>`` or ``_collision nan``)."""
        if "_collision " not in name:
            return None
        return json.loads(self.assignments.read(f"{name}.json"))

    @cache
    def query(self, name: str) -> Query:
        row = self.labels.loc[source_spectrum(name)]
        adduct = row["ionization"]
        parent, energies = _ms_header(self._entry(name))
        marker, label = name.rpartition("_collision ")[1:]
        energy = float(label) if marker else (energies.pop() if len(energies) == 1 else math.nan)
        neutral = parent - chem_utils.ion_to_mass[adduct]
        try:
            exact = chem_utils.formula_mass(row["formula"])
        except ValueError:  # charged formulas (e.g. "C12H10OP+") have no neutral mass; keep the parent mass
            exact = math.nan
        if math.isfinite(exact) and not abs(neutral - exact) <= MASS_FALLBACK_DA:
            neutral = exact
        return Query(
            name=str(name),
            formula=row["formula"],
            adduct=adduct,
            instrument=glacier_instrument(row["instrument"] or "Unknown"),
            collision_energy=energy,
            precursor_mz=parent if math.isfinite(parent) else neutral + chem_utils.ion_to_mass[adduct],
            neutral_mass=neutral,
        )

    def smiles(self, name: str) -> str:
        return self.labels.loc[source_spectrum(name), "smiles"]

    def raw_peaks(self, name: str) -> np.ndarray:
        """All peaks of the source ``.ms`` entry, ``[n, 2]`` (m/z, intensity)."""
        return _ms_peaks(self._entry(name))

    def peaks(self, name: str) -> np.ndarray:
        """MIST input peaks, ``[n, 2]``: the subformula table, or the merged spectrum for a name without one."""
        tree = self._table(name)
        if tree is None:
            return np.asarray(merge_ms_spectrum(self._entry(name)), dtype=np.float64).reshape(-1, 2)
        table = tree.get("output_tbl") or {}
        return np.column_stack((table.get("mz", []), table.get("ms2_inten", []))).astype(np.float64).reshape(-1, 2)

    def assigned_peaks(self, name: str) -> Peaks:
        """Peaks of the dataset's subformula table, as provided (the observation for test-time feedback)."""
        tree = self._table(name) or {}
        table = tree.get("output_tbl") or {"mz": [], "ms2_inten": [], "formula": []}
        masses = table.get("mono_mass") or table["mz"]
        formulas = table.get("formula") or [""] * len(masses)
        return Peaks(np.asarray(masses, dtype=np.float32), np.asarray(table["ms2_inten"], dtype=np.float32),
                     [f if isinstance(f, str) else "" for f in formulas])


def compact_peaks(row: dict) -> Peaks:
    """Assigned fragment peaks of a MIST compact-cache row, at their exact ion masses (the observation of a
    training spectrum in correction pairs)."""
    length = int(row["lengths"])
    fragments = np.flatnonzero(np.asarray(row["peak_type"][:length]) == 0)
    vectors = np.asarray(row["form_vec"][:length], dtype=np.int64)[fragments]
    ions = np.asarray(row["ion_vec"][:length], dtype=np.int64)[fragments]
    masses = vectors @ np.asarray(chem_utils.VALID_MONO_MASSES, dtype=np.float64)
    masses += np.asarray([chem_utils.ion_to_mass[chem_utils.ION_LST[i]] for i in ions], dtype=np.float64)
    return Peaks(masses.astype(np.float32), np.asarray(row["intens"][:length], dtype=np.float32)[fragments],
                 [chem_utils.vec_to_formula(v) for v in vectors])
