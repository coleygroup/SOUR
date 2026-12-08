"""Structure prediction for every test spectrum: ``sour-predict`` (SOUR-base or SOUR-full).

Writes one JSON line per query: ``{"name", "formula", "candidates": [{"smiles", "inchikey14", "origin", "score"}]}``
with candidates in rank order (``origin`` is ``base`` or ``revision``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from sour.chemistry import active_bits
from sour.decoder.model import load_decoder
from sour.decoder.tokenizer import PrefixBuilder, load_tokenizer
from sour.fingerprints import binarize, predict_cache
from sour.glacier import Simulator
from sour.inference.generate import Decoder, base_pool
from sour.inference.refine import QueryState, Ranking, Refiner, binned
from sour.spectra import SpectrumSource


def record(name: str, formula: str, pool) -> dict:
    return {
        "name": name,
        "formula": formula,
        "candidates": [
            {"smiles": c.smiles, "inchikey14": c.inchikey14, "origin": "revision" if c.revised else "base",
             "score": float(c.score)}
            for c in pool
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="configs/sour/{msg,canopus}/predict.yaml")
    parser.add_argument("--mode", choices=("base", "full"), default="full")
    parser.add_argument("--rounds", type=int, help="correction rounds for SOUR-full (default from the config)")
    parser.add_argument("--output", type=Path, required=True, help="JSONL; with --num-shards > 1, _SSS is appended")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    generation, refinement = config["generation"], config["refinement"]
    rounds = refinement["rounds"] if args.rounds is None else args.rounds

    source = SpectrumSource(config["dataset_root"])
    predictions = predict_cache(config["mist"], config["cache"], args.device)
    rows = np.arange(len(predictions.names))[args.shard::args.num_shards]
    queries = [source.query(predictions.names[i]) for i in rows]
    bits = [active_bits(row) for row in binarize(predictions.probabilities[rows])]

    tokenizer = load_tokenizer(config["decoder"])
    builder = PrefixBuilder(tokenizer)
    decoder = Decoder(load_decoder(config["decoder"], args.device), tokenizer)
    pools = []
    for start in range(0, len(rows), generation["batch_size"]):
        batch = range(start, min(start + generation["batch_size"], len(rows)))
        prompts = [builder.prefix(queries[j].formula, bits[j]) for j in batch]
        beams = decoder.beam_search(prompts, generation["num_beams"], generation["max_new_tokens"])
        pools += [base_pool(texts, queries[j].formula, predictions.probabilities[rows[j]])
                  for j, texts in zip(batch, beams)]
        print(f"SOUR-base {len(pools):,}/{len(rows):,}", flush=True)
    del decoder

    if args.mode == "full" and rounds > 0:
        correction_tokenizer = load_tokenizer(config["correction"], feedback=True)
        refiner = Refiner(
            Decoder(load_decoder(config["correction"], args.device), correction_tokenizer),
            Simulator(config["glacier"], args.device),
            Ranking(**config["ranking"]),
            parents=refinement["parents"],
            beams=refinement["num_beams"],
            max_new_tokens=refinement["max_new_tokens"],
            prompt_batch=refinement["batch_size"],
        )
        chunk = refinement["queries_per_chunk"]
        for start in range(0, len(rows), chunk):
            states = []
            for j in range(start, min(start + chunk, len(rows))):
                raw = source.raw_peaks(queries[j].name)
                states.append(QueryState(
                    query=queries[j], bits=bits[j],
                    observed=source.assigned_peaks(queries[j].name),
                    observed_binned=binned(raw[:, 0], raw[:, 1], queries[j].precursor_mz, pool="max"),
                    pool=pools[j],
                ))
            refiner.refine(states, rounds)
            for j, state in zip(range(start, start + len(states)), states):
                pools[j] = state.pool
            print(f"SOUR-full {start + len(states):,}/{len(rows):,}", flush=True)

    output = args.output
    if args.num_shards > 1:
        output = output.with_name(f"{output.stem}_{args.shard:03d}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for query, pool in zip(queries, pools):
            handle.write(json.dumps(record(query.name, query.formula, pool)) + "\n")
    print(f"wrote {len(pools):,} queries to {output}", flush=True)


if __name__ == "__main__":
    main()
