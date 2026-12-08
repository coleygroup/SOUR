"""Spectral feedback e(y, x') for a candidate structure (Appendix C.2).

Observed and simulated spectra are max-normalized; up to 100 peaks above relative intensity 0.01 and below the
precursor region are matched one-to-one within 20 ppm. Atom b of the candidate receives
v_b = sum_{matched q} I_q 1{b in A_q} - sum_{unmatched q} I_q 1{b in A_q}, normalized by max_b |v_b|.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
from rdkit import Chem

from sour.decoder.tokenizer import CONFIDENCE_BINS, INTENSITY_BINS, MAX_POSITIONS, SCORE_BINS

PPM = 20.0
MIN_RELATIVE_INTENSITY = 0.01
MAX_PEAKS = 100
PRECURSOR_MARGIN = 1.0  # peaks at or above precursor m/z - 1 Da are excluded
MAX_EDITS, MAX_KEEPS, MAX_MISSING = 16, 12, 12

ATOM_PATTERN = re.compile(
    r"(\[[^]]+\]|Cl|Br|Si|Se|Na|Mg|Ca|Fe|Zn|Cu|Ag|Au|Hg|As|Co|Ni|Mn|Cr|V|Ti|Sc|Li|K|B|C|N|O|P|S|F|I|b|c|n|o|s|p)"
)


@dataclass
class Feedback:
    edits: list[tuple[int, int]]     # (SAFE token position, negative score bin), most negative first
    keeps: list[tuple[int, int]]     # (SAFE token position, positive score bin), most positive first
    missing: list[tuple[str, int]]   # (subformula, intensity bin) of unexplained observed peaks
    confidence: int                  # matched fraction of considered peaks, in eighths

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Feedback":
        return cls([tuple(x) for x in value["edits"]], [tuple(x) for x in value["keeps"]],
                   [tuple(x) for x in value["missing"]], int(value["confidence"]))

    def control(self) -> "Feedback":
        """Corrupted control for the margin loss: edit and keep cues swapped, missing peaks reversed and inverted."""
        return Feedback(
            edits=[(p, -abs(s)) for p, s in self.keeps],
            keeps=[(p, abs(s)) for p, s in self.edits],
            missing=[(f, INTENSITY_BINS - 1 - i) for f, i in reversed(self.missing)],
            confidence=CONFIDENCE_BINS - 1 - self.confidence,
        )


def _normalized(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    peak = float(np.max(values)) if len(values) else 0.0
    return values / peak if peak > 0 else np.zeros_like(values)


def _selected(mz: np.ndarray, normalized: np.ndarray, limit_mz: float) -> np.ndarray:
    index = np.flatnonzero((normalized >= MIN_RELATIVE_INTENSITY) & (mz < limit_mz))
    if len(index) > MAX_PEAKS:
        index = index[np.argsort(normalized[index], kind="stable")[::-1][:MAX_PEAKS]]
    return index


def match_peaks(observed_mz, observed_intensity, simulated_mz, simulated_intensity, limit_mz):
    """Greedy one-to-one matching by shared intensity, then mass error.

    Returns (matched (simulated, observed) pairs, unmatched simulated, unmatched observed).
    """
    observed_mz, simulated_mz = np.asarray(observed_mz, float), np.asarray(simulated_mz, float)
    observed_norm, simulated_norm = _normalized(observed_intensity), _normalized(simulated_intensity)
    observed = _selected(observed_mz, observed_norm, limit_mz)
    simulated = _selected(simulated_mz, simulated_norm, limit_mz)
    by_mass = observed[np.argsort(observed_mz[observed], kind="stable")]
    sorted_mz = observed_mz[by_mass]
    pairs = []
    for s in simulated:
        tolerance = max(abs(simulated_mz[s]) * PPM * 1e-6, 1e-8)
        lo = np.searchsorted(sorted_mz, simulated_mz[s] - tolerance, side="left")
        hi = np.searchsorted(sorted_mz, simulated_mz[s] + tolerance, side="right")
        for o in by_mass[lo:hi]:
            error = abs(observed_mz[o] - simulated_mz[s]) / tolerance
            pairs.append((-min(simulated_norm[s], observed_norm[o]), error, int(s), int(o)))
    pairs.sort()
    used_s, used_o, matches = set(), set(), []
    for _, _, s, o in pairs:
        if s not in used_s and o not in used_o:
            used_s.add(s)
            used_o.add(o)
            matches.append((s, o))
    return matches, [int(s) for s in simulated if s not in used_s], [int(o) for o in observed if o not in used_o]


def atom_scores(fragments: np.ndarray, intensity: np.ndarray, matched: list[int], unmatched: list[int]) -> np.ndarray:
    normalized = _normalized(intensity)
    scores = np.zeros(fragments.shape[1], dtype=np.float32)
    for q in matched:
        scores[fragments[q]] += normalized[q]
    for q in unmatched:
        scores[fragments[q]] -= normalized[q]
    scale = float(np.max(np.abs(scores))) if len(scores) else 0.0
    return scores / scale if scale > 0 else scores


def smiles_atom_order(smiles: str) -> list[int]:
    """Character -> atom index in SMILES parse order (atoms map to themselves, bonds/branches forward, ring
    closures and branch ends backward)."""
    owner = [-1] * len(smiles)
    for atom, match in enumerate(ATOM_PATTERN.finditer(smiles)):
        owner[match.start():match.end()] = [atom] * (match.end() - match.start())
    last = -1
    for i, char in enumerate(smiles):
        if owner[i] >= 0:
            last = owner[i]
        elif char.isdigit() or char in "%)":
            owner[i] = last
        elif char in "(=#$-:/\\":
            owner[i] = next((a for a in owner[i + 1:] if a >= 0), last)
    return owner


def token_scores(safe: str, scores: np.ndarray, tokenizer) -> list[float]:
    """Score of each SAFE token: the most negative score of its atoms if any is negative, else the largest."""
    owner = smiles_atom_order(safe)
    values = []
    for start, end in tokenizer(safe, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]:
        atoms = {owner[i] for i in range(start, end) if 0 <= i < len(owner) and owner[i] >= 0}
        atom_values = [float(scores[a]) for a in atoms if a < len(scores)]
        values.append(0.0 if not atom_values else min(atom_values) if min(atom_values) < 0 else max(atom_values))
    return values


def scores_in_safe_order(simulated_smiles: str, safe: str, scores: np.ndarray) -> np.ndarray:
    """Re-index atom scores from GLACIER's atom order to the parse order of the SAFE string."""
    if safe == simulated_smiles:
        return scores
    match = Chem.MolFromSmiles(simulated_smiles).GetSubstructMatch(Chem.MolFromSmiles(safe))
    return scores[list(match)] if len(match) == len(scores) else scores


def build_feedback(observed, simulation, safe: str, precursor_mz: float, tokenizer) -> Feedback:
    """Feedback for candidate ``safe`` against observed ``Peaks``.

    ``simulation`` is the candidate's GLACIER ``Simulation``; ``safe`` is the SAFE string of ``simulation.smiles``.
    """
    limit = precursor_mz - PRECURSOR_MARGIN
    matches, unmatched_sim, unmatched_obs = match_peaks(
        observed.mz, observed.intensity, simulation.mz, simulation.intensity, limit
    )
    scores = atom_scores(simulation.fragments, simulation.intensity, [s for s, _ in matches], unmatched_sim)
    scores = scores_in_safe_order(simulation.smiles, safe, scores)
    quantized = [
        (i, int(np.clip(np.rint(v * SCORE_BINS), -SCORE_BINS, SCORE_BINS)), abs(v))
        for i, v in enumerate(token_scores(safe, scores, tokenizer)[:MAX_POSITIONS])
    ]
    edits = sorted((q for q in quantized if q[1] < 0), key=lambda q: (-q[2], q[0]))[:MAX_EDITS]
    keeps = sorted((q for q in quantized if q[1] > 0), key=lambda q: (-q[2], q[0]))[:MAX_KEEPS]
    observed_norm = _normalized(observed.intensity)
    missing = []
    for o in sorted(unmatched_obs, key=lambda o: (-observed_norm[o], o)):
        formula = observed.formulas[o] if o < len(observed.formulas) else ""
        if formula:
            missing.append((formula, int(np.clip(np.floor(observed_norm[o] * INTENSITY_BINS), 0, INTENSITY_BINS - 1))))
        if len(missing) == MAX_MISSING:
            break
    considered = len(matches) + len(unmatched_sim) + len(unmatched_obs)
    confidence = int(np.clip(np.floor(len(matches) / considered * CONFIDENCE_BINS), 0, CONFIDENCE_BINS - 1)) \
        if considered else 0
    return Feedback(
        edits=[(i, s) for i, s, _ in edits],
        keeps=[(i, s) for i, s, _ in keeps],
        missing=missing,
        confidence=confidence,
    )
