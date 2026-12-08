"""Correction pairs from fingerprint neighbors of labelled training structures (Appendix C.2): ``sour-build-pairs``.

A training reference is a labelled structure under one adduct. Its k-th PubChem fingerprint neighbor x' is paired
with the reference's spectra in turn (spectrum k mod n). Neighbors with the reference's connectivity or with
T(z(x'), z(x)) outside [0.2, 0.98] are dropped. x' is simulated with GLACIER under the spectrum's adduct, instrument
and collision energy; the prompt carries the MIST^SOUR prediction z^ = E(y) >= 0.213, x' and e(y, x'), with y the
assigned fragment peaks of the training spectrum in the compact cache.

Neighbors are the per-anchor ranked lists written by ``sour-retrieve-neighbors`` (anchors are the same
(structure, adduct) references), read before their cross-anchor deduplication.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from mist.data.compact import CompactFeatureDataset

from sour.chemistry import active_bits, inchikey14, morgan_fingerprint, smiles_to_safe, tanimoto
from sour.decoder.correction import CorrectionPrompt
from sour.decoder.feedback import build_feedback
from sour.decoder.tokenizer import load_tokenizer
from sour.encoder.library import Library
from sour.fingerprints import binarize, predict_cache
from sour.glacier import Condition, Simulator
from sour.spectra import SpectrumSource, compact_peaks

MIN_TANIMOTO, MAX_TANIMOTO = 0.2, 0.98
CHUNK = 256  # references per GLACIER/feedback chunk


def read_neighbors(path: Path, library: Path, max_rank: int) -> dict[tuple[str, str], list[str]]:
    """(structure, adduct) -> SMILES of its ``max_rank`` nearest library molecules, most similar first."""
    table = np.load(path)
    ids = table["neighbor_ids"][:, :max_rank]
    smiles = Library(library).read(np.unique(ids), "smiles")
    lookup = dict(zip(np.unique(ids).tolist(), smiles.tolist()))
    return {
        (str(structure), str(adduct)): [lookup[i] for i in ids[row].tolist()]
        for structure, adduct, row in zip(table["anchor_structures"], table["anchor_adducts"],
                                          table["anchor_fingerprint"])
    }


def references(names: np.ndarray, structure_ids: np.ndarray, source) -> list[tuple[tuple[str, str], list[str]]]:
    """Training references (structure, adduct) with their spectra, in a deterministic order."""
    groups = defaultdict(list)
    for name, structure in zip(names, structure_ids):
        groups[(str(structure), source.query(name).adduct)].append(name)
    return [(reference, sorted(groups[reference])) for reference in sorted(groups)]


def candidate_requests(reference, spectra, neighbors, source, conditions):
    """(spectrum, neighbor SMILES, condition) requests for one reference after the identity and similarity filters."""
    structure = reference[0]
    target_fp = morgan_fingerprint(source.smiles(spectra[0]))
    requests = []
    for k, smiles in enumerate(neighbors.get(reference, [])):
        fingerprint = morgan_fingerprint(smiles)
        if fingerprint is None or inchikey14(smiles) in (None, structure):
            continue
        if MIN_TANIMOTO <= tanimoto(fingerprint, target_fp) <= MAX_TANIMOTO:
            spectrum = spectra[k % len(spectra)]
            requests.append((spectrum, smiles, conditions(spectrum)))
    return requests


def build(args: argparse.Namespace) -> None:
    source = SpectrumSource(args.dataset_root)
    predictions = predict_cache(args.mist, args.train_cache, args.device)
    cache = CompactFeatureDataset(args.train_cache)
    row_of = {str(name): i for i, name in enumerate(predictions.names)}
    bits = {name: active_bits(row) for name, row in zip(predictions.names, binarize(predictions.probabilities))}
    neighbors = read_neighbors(args.neighbors, args.library, args.max_rank)
    simulator = Simulator(args.glacier, args.device)
    tokenizer = load_tokenizer(args.tokenizer, feedback=True)
    prompt = CorrectionPrompt(tokenizer)

    def conditions(name):
        query = source.query(name)
        return Condition(query.adduct, query.instrument, query.collision_energy)

    work = references(predictions.names, predictions.structure_ids, source)[args.shard::args.num_shards]
    args.output.mkdir(parents=True, exist_ok=True)
    written = 0
    with (args.output / f"pairs_{args.shard:03d}.jsonl").open("w") as handle:
        for start in range(0, len(work), CHUNK):
            requests = [r for reference, spectra in work[start:start + CHUNK]
                        for r in candidate_requests(reference, spectra, neighbors, source, conditions)]
            simulations = simulator.simulate([(smiles, condition) for _, smiles, condition in requests])
            for (spectrum, _, _), simulation in zip(requests, simulations):
                if simulation is None or not (current := smiles_to_safe(simulation.smiles)):
                    continue
                query = source.query(spectrum)
                feedback = build_feedback(compact_peaks(cache[row_of[spectrum]]), simulation, current,
                                          query.precursor_mz, tokenizer)
                record = {
                    "spec": spectrum,
                    "formula": query.formula,
                    "bits": bits[spectrum],
                    "current_safe": current,
                    "target_safe": smiles_to_safe(source.smiles(spectrum)),
                    "round": 1,
                    "feedback": feedback.to_dict(),
                }
                if prompt.example(record) is None or prompt.example(record, control=True) is None:
                    continue
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                written += 1
            print(f"references {min(start + CHUNK, len(work)):,}/{len(work):,}: {written:,} pairs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="data/msg_all or data/canopus_all")
    parser.add_argument("--train-cache", type=Path, required=True, help="e.g. data/compact/msg/train")
    parser.add_argument("--neighbors", type=Path, required=True, help="sour-retrieve-neighbors output (.npz)")
    parser.add_argument("--library", type=Path, default=Path("data/pubchem/library"))
    parser.add_argument("--max-rank", type=int, required=True, help="64 (MSG) or 176 (NPLIB1)")
    parser.add_argument("--mist", type=Path, required=True, help="MIST^SOUR checkpoint")
    parser.add_argument("--glacier", type=Path, required=True)
    parser.add_argument("--tokenizer", default="datamol-io/safe-gpt")
    parser.add_argument("--output", type=Path, required=True, help="directory for pairs_SSS.jsonl")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
