"""De novo metrics (Acc@k, Tani@k) and the ``sour-evaluate`` command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sour.chemistry import METRIC_FINGERPRINT_BITS, inchikey14, morgan_fingerprint, tanimoto
from sour.spectra import source_spectrum

CUTOFFS = (1, 10)


def score_query(target_smiles: str, candidates: list[str], cutoffs=CUTOFFS) -> dict[str, float]:
    """Exact InChIKey-14 recovery and max 2048-bit Morgan Tanimoto in the top k; empty lists score 0."""
    target_key = inchikey14(target_smiles)
    target_fp = morgan_fingerprint(target_smiles, n_bits=METRIC_FINGERPRINT_BITS)
    keys = [inchikey14(smiles) for smiles in candidates]
    similarities = [
        tanimoto(target_fp, fp)
        if (fp := morgan_fingerprint(smiles, n_bits=METRIC_FINGERPRINT_BITS)) is not None
        else 0.0
        for smiles in candidates
    ]
    scores = {}
    for k in cutoffs:
        scores[f"acc@{k}"] = float(target_key in keys[:k])
        scores[f"tani@{k}"] = max(similarities[:k], default=0.0)
    return scores


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys() if rows else ()
    return {"num_spectra": len(rows), **{key: float(np.mean([row[key] for row in rows])) for key in keys}}


def read_predictions(paths: list[Path]) -> dict[str, list[str]]:
    predictions = {}
    for path in paths:
        with path.open() as handle:
            for line in handle:
                record = json.loads(line)
                predictions[record["name"]] = [item["smiles"] for item in record["candidates"]]
    return predictions


def evaluate(predictions: dict[str, list[str]], names: list[str], labels: pd.DataFrame) -> dict:
    target = labels.set_index("spec")["smiles"]
    rows = [score_query(target[source_spectrum(name)], predictions.get(name, [])) for name in names]
    return aggregate(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SOUR predictions over every test spectrum.")
    parser.add_argument("--predictions", type=Path, nargs="+", required=True, help="sour-predict jsonl file(s)")
    parser.add_argument("--test-cache", type=Path, required=True, help="compact test cache (defines the denominator)")
    parser.add_argument("--labels", type=Path, required=True, help="labels.tsv of the source dataset")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from mist.data.compact import CompactFeatureDataset
    from mist.evaluate_scaled import _load_metadata

    names, _ = _load_metadata(CompactFeatureDataset(args.test_cache))
    labels = pd.read_csv(args.labels, sep="\t", dtype=str, keep_default_na=False)
    result = evaluate(read_predictions(args.predictions), list(names), labels)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
