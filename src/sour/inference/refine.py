"""Test-time correction rounds and Eq. 16 ranking (Section 4.4, Appendix C.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sour.chemistry import (
    FINGERPRINT_BITS, inchikey14, molecular_formula, morgan_fingerprint, safe_to_smiles, smiles_to_safe, tanimoto,
)
from sour.decoder.correction import CorrectionPrompt
from sour.decoder.feedback import build_feedback
from sour.decoder.tokenizer import CONTEXT_LENGTH
from sour.glacier import Condition, Simulation, Simulator
from sour.inference.generate import Candidate, Decoder
from sour.spectra import Peaks, Query

NUM_BINS, UPPER_MZ = 15_000, 1_500.0  # 0.1-Da bins


@dataclass
class Ranking:
    w_spec: float
    w_fp: float
    b_rev: float
    pool_size: int = 50  # K


def binned(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, pool: str) -> dict[int, float]:
    """Sparse 0.1-Da binned spectrum, precursor region removed (bins at or above precursor m/z - 1 Da)."""
    index = np.floor(np.asarray(mz, float) * ((NUM_BINS - 1) / UPPER_MZ)).astype(np.int64) + 1
    keep = (index >= 0) & (index < NUM_BINS) & (index < int((precursor_mz - 1.0) * (NUM_BINS / UPPER_MZ)))
    spectrum: dict[int, float] = {}
    for i, value in zip(index[keep].tolist(), np.asarray(intensity, float)[keep].tolist()):
        spectrum[i] = max(spectrum.get(i, 0.0), value) if pool == "max" else spectrum.get(i, 0.0) + value
    return spectrum


def spectral_distance(observed: dict[int, float], simulated: dict[int, float]) -> float:
    """Normalized Jensen-Shannon distance [2H((y+y')/2) - H(y) - H(y')] / log 4 on unit-sum spectra."""
    observed = {k: v for k, v in observed.items() if v > 0}
    simulated = {k: v for k, v in simulated.items() if v > 0}
    total_o, total_s = sum(observed.values()), sum(simulated.values())
    if total_o <= 0 or total_s <= 0:
        return 1.0
    p = {k: v / total_o for k, v in observed.items()}
    q = {k: v / total_s for k, v in simulated.items()}

    def entropy(values) -> float:
        return -sum(v * math.log(v + 1e-22) for v in values if v > 0)

    mixture = [0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in p.keys() | q.keys()]
    return (2 * entropy(mixture) - entropy(p.values()) - entropy(q.values())) / math.log(4)


def rank_pool(pool: list[Candidate], revisions: list[Candidate], distances: list[float], conditioning: np.ndarray,
              ranking: Ranking) -> list[Candidate]:
    """Eq. 16 over ``pool + revisions``: ascending a(x)/max(1, K-1) + w_spec d_spec + w_fp (1 - T(z^, z(x)))
    + b_rev 1{revised}; keep K.

    a(x) is the zero-based rank in the incoming pool; a revision of parent rank p from correction beam r has
    a(x) = p + (r + 1)/5. ``distances`` follow ``pool + revisions``; NaN (no simulation) counts as d_spec = 1.
    """
    scale = max(1, ranking.pool_size - 1)
    priors = [float(i) for i in range(len(pool))] + [c.parent_rank + (c.beam_rank + 1) / 5 for c in revisions]
    candidates = [*pool, *revisions]
    for i, (candidate, prior, distance) in enumerate(zip(candidates, priors, distances)):
        candidate.score = (
            prior / scale
            + ranking.w_spec * (distance if math.isfinite(distance) else 1.0)
            + ranking.w_fp * (1.0 - tanimoto(conditioning, candidate.fingerprint))
            + (ranking.b_rev if i >= len(pool) else 0.0)
        )
    order = sorted(range(len(candidates)), key=lambda i: (candidates[i].score, i))
    return [candidates[i] for i in order[: ranking.pool_size]]


def parse_revisions(safe_strings: list[str], formula: str, parent_rank: int) -> list[Candidate]:
    """Valid revisions with exactly the query formula, in correction-beam order."""
    revisions = []
    for rank, text in enumerate(safe_strings):
        smiles = safe_to_smiles(text)
        if smiles is None or molecular_formula(smiles) != formula:
            continue
        key, fingerprint = inchikey14(smiles), morgan_fingerprint(smiles)
        if key and fingerprint is not None:
            revisions.append(Candidate(smiles, key, fingerprint, rank, revised=True, parent_rank=parent_rank))
    return revisions


def new_revisions(pool: list[Candidate], revisions: list[Candidate]) -> list[Candidate]:
    """Revisions with a connectivity not yet in the pool, first occurrence by (parent rank, beam rank)."""
    seen = {c.inchikey14 for c in pool}
    kept = []
    for candidate in sorted(revisions, key=lambda c: (c.parent_rank, c.beam_rank)):
        if candidate.inchikey14 not in seen:
            seen.add(candidate.inchikey14)
            kept.append(candidate)
    return kept


@dataclass
class QueryState:
    """One test query during refinement."""

    query: Query
    bits: list[int]                   # active bits of z^ = E(y) >= 0.213
    observed: Peaks                   # assigned observed peaks, for feedback
    observed_binned: dict[int, float]  # binned observed spectrum, for d_spec
    pool: list[Candidate]
    simulations: dict[str, Simulation | None] = field(default_factory=dict)  # by InChIKey-14

    @property
    def conditioning(self) -> np.ndarray:
        z = np.zeros(FINGERPRINT_BITS, dtype=np.uint8)
        z[self.bits] = 1
        return z

    @property
    def condition(self) -> Condition:
        return Condition(self.query.adduct, self.query.instrument, self.query.collision_energy)


class Refiner:
    """Rounds of SOUR-full test-time correction (Section 4.4)."""

    def __init__(self, decoder: Decoder, simulator: Simulator, ranking: Ranking, parents: int = 8,
                 beams: int = 8, max_new_tokens: int = 192, prompt_batch: int = 16):
        self.decoder = decoder
        self.simulator = simulator
        self.ranking = ranking
        self.parents = parents
        self.beams = beams
        self.max_new_tokens = max_new_tokens
        self.prompt_batch = prompt_batch
        self.prompt = CorrectionPrompt(decoder.tokenizer)

    def _simulate(self, states: list[QueryState], candidates: list[list[Candidate]]) -> None:
        requests, owners = [], []
        for state, group in zip(states, candidates):
            for candidate in group:
                if candidate.inchikey14 not in state.simulations:
                    state.simulations[candidate.inchikey14] = None
                    requests.append((candidate.smiles, state.condition))
                    owners.append((state, candidate.inchikey14))
        for (state, key), simulation in zip(owners, self.simulator.simulate(requests)):
            state.simulations[key] = simulation

    def _distance(self, state: QueryState, candidate: Candidate) -> float:
        simulation = state.simulations.get(candidate.inchikey14)
        if simulation is None:
            return math.nan
        predicted = binned(simulation.mz, simulation.intensity, state.query.precursor_mz, pool="sum")
        return spectral_distance(state.observed_binned, predicted)

    def round(self, states: list[QueryState], round_index: int) -> None:
        """One correction round over a batch of queries; updates every ``state.pool`` in place."""
        self._simulate(states, [s.pool for s in states])
        jobs = []  # (state index, parent rank, prompt)
        for i, state in enumerate(states):
            for rank, parent in enumerate(state.pool[: self.parents]):
                simulation = state.simulations.get(parent.inchikey14)
                current = smiles_to_safe(simulation.smiles) if simulation is not None else None
                if not current:
                    continue
                feedback = build_feedback(state.observed, simulation, current, state.query.precursor_mz,
                                          self.decoder.tokenizer)
                prompt = self.prompt.prompt(state.query.formula, state.bits, current, feedback, round_index)
                if len(prompt) < CONTEXT_LENGTH:
                    jobs.append((i, rank, prompt))
        revisions: list[list[Candidate]] = [[] for _ in states]
        for start in range(0, len(jobs), self.prompt_batch):
            chunk = jobs[start:start + self.prompt_batch]
            outputs = self.decoder.beam_search([p for _, _, p in chunk], self.beams, self.max_new_tokens)
            for (i, rank, _), texts in zip(chunk, outputs):
                revisions[i].extend(parse_revisions(texts, states[i].query.formula, rank))
        revisions = [new_revisions(s.pool, r) for s, r in zip(states, revisions)]
        self._simulate(states, revisions)
        for state, revised in zip(states, revisions):
            distances = [self._distance(state, c) for c in [*state.pool, *revised]]
            state.pool = rank_pool(state.pool, revised, distances, state.conditioning, self.ranking)

    def refine(self, states: list[QueryState], rounds: int = 1) -> None:
        for round_index in range(1, rounds + 1):
            self.round(states, round_index)
