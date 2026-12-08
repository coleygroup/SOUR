"""Read the annotations of a synthetic GLACIER training cache.

Each cache built by ``mist-build-simulated-cache`` also carries, per spectrum,
the source molecule, the simulation condition, the full predicted peak list
and the heavy-atom substructure that explains each peak::

    manifest.json
    molecules.h5      smiles, inchikey, formula       (indexed by ``molecule``)
    conditions.tsv    adduct, instrument, collision_energy (indexed by ``condition``)
    parts/part_XXXX/
        form_vec ion_vec intens peak_type lengths instruments fingerprints
        molecule condition num_peaks peak_mz peak_intensity fragment_mask compact_peak

``fragment_mask[i, j]`` is a little-endian bitmap over the RDKit heavy-atom
indices of ``smiles[molecule[i]]``. ``compact_peak[i, k]`` is the peak index
behind the k-th model input peak, or -1 for padding.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class Peak:
    mz: float
    intensity: float
    atoms: tuple[int, ...]


@dataclass(frozen=True)
class Spectrum:
    smiles: str
    inchikey: str
    formula: str
    adduct: str
    instrument: str
    collision_energy: float
    peaks: tuple[Peak, ...]
    model_peaks: tuple[int, ...]


def mask_atoms(words: np.ndarray) -> tuple[int, ...]:
    bits = np.unpackbits(np.ascontiguousarray(words, dtype="<u8").view(np.uint8), bitorder="little")
    return tuple(int(i) for i in np.flatnonzero(bits))


class SyntheticDataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.part_paths = [self.root / part["path"] for part in self.manifest["parts"]]
        self.offsets = np.cumsum([0] + [part["rows"] for part in self.manifest["parts"]])
        with h5py.File(self.root / "molecules.h5", "r") as handle:
            self.smiles = handle["smiles"].asstr()[:]
            self.inchikey = handle["inchikey"].asstr()[:]
            self.formula = handle["formula"].asstr()[:]
        with (self.root / "conditions.tsv").open() as handle:
            self.conditions = [
                (row["adduct"], row["instrument"], float(row["collision_energy"]))
                for row in csv.DictReader(handle, delimiter="\t")
            ]
        self._parts: dict[int, dict[str, np.ndarray]] = {}

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def part(self, index: int) -> dict[str, np.ndarray]:
        if index not in self._parts:
            self._parts[index] = {
                path.stem: np.load(path, mmap_mode="r")
                for path in sorted(self.part_paths[index].glob("*.npy"))
            }
        return self._parts[index]

    def __getitem__(self, row: int) -> Spectrum:
        if not 0 <= row < len(self):
            raise IndexError(row)
        index = int(np.searchsorted(self.offsets, row, side="right") - 1)
        arrays = self.part(index)
        local = row - int(self.offsets[index])
        molecule = int(arrays["molecule"][local])
        adduct, instrument, energy = self.conditions[int(arrays["condition"][local])]
        count = int(arrays["num_peaks"][local])
        peaks = tuple(
            Peak(float(mz), float(intensity), mask_atoms(mask))
            for mz, intensity, mask in zip(
                arrays["peak_mz"][local, :count],
                arrays["peak_intensity"][local, :count],
                arrays["fragment_mask"][local, :count],
            )
        )
        compact = arrays["compact_peak"][local]
        return Spectrum(
            smiles=str(self.smiles[molecule]),
            inchikey=str(self.inchikey[molecule]),
            formula=str(self.formula[molecule]),
            adduct=adduct,
            instrument=instrument,
            collision_energy=energy,
            peaks=peaks,
            model_peaks=tuple(int(i) for i in compact[compact >= 0]),
        )
