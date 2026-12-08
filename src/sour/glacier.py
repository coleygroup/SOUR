"""GLACIER forward simulation (``mist.glacier``): batched spectra with optional fragment atom masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem

from mist.utils.chem_utils import instrument_to_type

GLACIER_INSTRUMENTS = {"orbitrap": "Orbitrap", "qtof": "QTOF"}
TOP_PEAKS = 100


def glacier_instrument(label: str) -> str:
    """GLACIER instrument for a dataset or MIST instrument label (Orbitrap, QTOF or Unknown)."""
    return GLACIER_INSTRUMENTS.get(instrument_to_type.get(label, label), "Unknown")


@dataclass(frozen=True)
class Condition:
    adduct: str
    instrument: str          # GLACIER instrument name
    collision_energy: float  # NaN selects GLACIER's merged-energy embedding


@dataclass
class Simulation:
    smiles: str
    mz: np.ndarray                 # [k]
    intensity: np.ndarray          # [k]
    fragments: np.ndarray | None   # bool [k, atoms]: atoms of the fragment explaining each peak

    @property
    def peaks(self) -> np.ndarray:
        return np.column_stack((self.mz, self.intensity))

    def top(self, k: int = TOP_PEAKS) -> "Simulation":
        """The ``k`` most intense peaks, by decreasing intensity."""
        order = np.argsort(-self.intensity, kind="stable")[:k]
        fragments = None if self.fragments is None else self.fragments[order]
        return Simulation(self.smiles, self.mz[order], self.intensity[order], fragments)


def predict(model, smiles: list[str], conditions: list[Condition], device, *,
            fragments: bool = True) -> list[Simulation | None]:
    """Batched GLACIER predictions; a failing batch is retried per molecule, ``None`` marks failures."""
    try:
        with torch.inference_mode():
            output = model.predict_mol(
                list(smiles), [float(c.collision_energy) for c in conditions], [c.adduct for c in conditions],
                device, [c.instrument for c in conditions],
            )
    except Exception:
        if len(smiles) == 1:
            return [None]
        return [p for s, c in zip(smiles, conditions) for p in predict(model, [s], [c], device, fragments=fragments)]
    spectra = [spec.float().cpu().numpy() for spec in output["spec"]]
    masks = [frag.cpu().numpy() > 0 if fragments else None for frag in output["frag"]]
    return [Simulation(s, spec[:, 0], spec[:, 1], mask) for s, spec, mask in zip(smiles, spectra, masks)]


class Simulator:
    """Simulate candidate structures for refinement and correction pairs."""

    def __init__(self, checkpoint, device: str = "cuda", batch_size: int = 64):
        from mist.glacier.predict import load_glacier

        self.model = load_glacier(checkpoint, device)
        self.device = device
        self.batch_size = batch_size

    def simulate(self, requests: list[tuple[str, Condition]]) -> list[Simulation | None]:
        """Top-100 spectra with fragment masks over the atoms of the GLACIER-normalized SMILES."""
        from mist.data.simulation_utils import SimulationPlanError, normalize_glacier_smiles

        valid = []
        for index, (smiles, condition) in enumerate(requests):
            try:
                valid.append((index, normalize_glacier_smiles(smiles), condition))
            except SimulationPlanError:
                pass
        results: list[Simulation | None] = [None] * len(requests)
        for start in range(0, len(valid), self.batch_size):
            chunk = valid[start:start + self.batch_size]
            predicted = predict(self.model, [c[1] for c in chunk], [c[2] for c in chunk], self.device)
            for (index, smiles, _), simulation in zip(chunk, predicted):
                if simulation is not None:
                    atoms = Chem.MolFromSmiles(smiles).GetNumAtoms()
                    simulation.fragments = simulation.fragments[:, :atoms]
                    results[index] = simulation.top()
        return results
