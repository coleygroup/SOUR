"""Molecule conversions shared by the encoder and decoder halves of SOUR."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import safe as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

FINGERPRINT_BITS = 4096
METRIC_FINGERPRINT_BITS = 2048


def load_exclusion(path) -> frozenset[str]:
    """Held-out InChIKey-14 connectivities (``data/exclude_inchikey.csv``)."""
    return frozenset(pd.read_csv(path, dtype=str)["inchikey_2d"])


@lru_cache(maxsize=1)
def _safe_converter() -> sf.SAFEConverter:
    # No fragmentation: SAFE strings are canonical stereo-free SMILES in SAFE notation.
    return sf.SAFEConverter(slicer=None, ignore_stereo=True)


@lru_cache(maxsize=4)
def _morgan(n_bits: int, radius: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def mol_from_smiles(smiles: str | None) -> Chem.Mol | None:
    """Parse SMILES and drop stereochemistry; ``None`` if RDKit rejects it."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is not None:
        Chem.RemoveStereochemistry(mol)
    return mol


def _as_mol(value: Chem.Mol | str) -> Chem.Mol | None:
    return mol_from_smiles(value) if isinstance(value, str) else value


def canonical_smiles(smiles: str) -> str | None:
    mol = mol_from_smiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def inchikey14(value: Chem.Mol | str) -> str | None:
    """Connectivity block (first 14 characters) of the InChIKey."""
    mol = _as_mol(value)
    if mol is None:
        return None
    try:
        mol = Chem.Mol(mol)
        Chem.RemoveStereochemistry(mol)
        key = Chem.MolToInchiKey(mol)
    except Exception:
        return None
    return key[:14] if key else None


def molecular_formula(value: Chem.Mol | str) -> str | None:
    mol = _as_mol(value)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


def morgan_fingerprint(
    value: Chem.Mol | str, n_bits: int = FINGERPRINT_BITS, radius: int = 2
) -> np.ndarray | None:
    """Radius-2 Morgan bit vector without chirality, as uint8."""
    mol = _as_mol(value)
    if mol is None:
        return None
    return _morgan(n_bits, radius).GetFingerprintAsNumPy(mol).astype(np.uint8)


def active_bits(fingerprint: np.ndarray) -> list[int]:
    return np.flatnonzero(np.asarray(fingerprint) > 0).tolist()


def tanimoto(first: np.ndarray, second: np.ndarray) -> float:
    a, b = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def soft_tanimoto(probabilities, bits):
    """sum(p z) / max(sum p + sum z - sum(p z), 1e-8) for probabilities p and bits z ([d] or [N, d], numpy or torch)."""
    intersection = bits @ probabilities
    union = probabilities.sum() + bits.sum(-1) - intersection
    return intersection / union.clip(min=1e-8)


def smiles_to_safe(smiles: str) -> str | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        return _safe_converter().encoder(Chem.MolToSmiles(mol), allow_empty=True)
    except Exception:
        return None


def safe_to_smiles(safe_text: str) -> str | None:
    """Decode SAFE to canonical stereo-free SMILES; ``None`` for invalid strings."""
    if not safe_text:
        return None
    try:
        smiles = sf.decode(safe_text, canonical=True, ignore_errors=True)
    except Exception:
        return None
    return canonical_smiles(smiles) if smiles else None
