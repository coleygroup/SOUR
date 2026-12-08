"""Phase 1 synthetic spectra: simulation plans, GLACIER prediction, MIST conversion.

One simulation directory holds one synthetic set::

    sour-simulate plan-queries   --retrieval R --library L --dataset-name msg_all --top-k 64 --output SIM
    sour-simulate plan-neighbors --neighbors N.npz --library L --dataset-name msg_all --top-k 70 [--max-rows M] --output SIM
    sour-simulate predict  --simulation SIM --glacier G.ckpt --shard i --num-shards n
    sour-simulate convert  --simulation SIM --output data/sour/msg/query --conditioning test_queries

A plan crosses every retrieved (molecule, adduct, instrument) relation with the
collision energies 10-50 eV and keeps each molecule-adduct-instrument-energy
tuple once. ``convert`` runs the coleygroup/MIST converter
(``mist.data.build_simulated_cache``), which recovers peak formulas from the
GLACIER fragment masks and writes the MIST synthetic layout.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from mist.data import build_simulated_cache
from mist.data.simulation_utils import write_json_atomic
from sour.encoder.library import Library
from sour.glacier import TOP_PEAKS, Condition, Simulation, predict

COLLISION_ENERGIES = (10.0, 20.0, 30.0, 40.0, 50.0)
MASK_WORDS = 2
WORK_ROWS = 100_000


def build_plan(
    molecules: np.ndarray,
    adducts: np.ndarray,
    instruments: np.ndarray,
    energies: tuple[float, ...] = COLLISION_ENERGIES,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str, float]]]:
    """Cross relations with energies and deduplicate (molecule, setting) tuples.

    Returns molecule ids and setting ids sorted by molecule, and the settings
    ``(adduct, instrument, energy)``.
    """

    pairs = pd.Series([f"{a}\t{i}" for a, i in zip(adducts, instruments)])
    pair_codes, pair_names = pd.factorize(pairs, sort=True)
    settings = [
        (*name.split("\t"), float(energy)) for name in pair_names for energy in energies
    ]
    unique_molecules, molecule_index = np.unique(np.asarray(molecules, np.uint64), return_inverse=True)
    setting = pair_codes[:, None] * len(energies) + np.arange(len(energies))[None, :]
    keys = np.unique(
        np.repeat(molecule_index, len(energies)).astype(np.int64) * len(settings) + setting.ravel()
    )
    return unique_molecules[keys // len(settings)], (keys % len(settings)).astype(np.uint16), settings


def subsample_rows(rows: int, max_rows: int | None, seed: int) -> np.ndarray:
    """Uniform subsample without replacement, kept in plan order."""

    if max_rows is None or max_rows >= rows:
        return np.arange(rows)
    return np.sort(np.random.default_rng(seed).choice(rows, size=max_rows, replace=False))


def _pack(values) -> tuple[np.ndarray, np.ndarray]:
    encoded = [str(value).encode() for value in values]
    offsets = np.zeros(len(encoded) + 1, dtype=np.uint64)
    offsets[1:] = np.cumsum([len(value) for value in encoded])
    return np.frombuffer(b"".join(encoded), dtype=np.uint8), offsets


def write_plan(
    output: Path,
    library: Library,
    molecules: np.ndarray,
    setting_ids: np.ndarray,
    settings: list[tuple[str, str, float]],
    dataset_name: str,
) -> dict:
    """Write a plan in the simulation layout read by ``mist.data.build_simulated_cache``."""

    plan = output / "plan"
    (plan / "parts" / "part_000").mkdir(parents=True, exist_ok=True)
    unique, local = np.unique(molecules, return_inverse=True)
    with h5py.File(plan / "catalog.h5", "w") as handle:
        for name in ("smiles", "formula"):
            payload, offsets = _pack(library.read(unique, name))
            handle[f"{name}_bytes"], handle[f"{name}_offsets"] = payload, offsets
        handle["inchikey"] = library.read(unique, "inchikey").astype("S27")
    np.save(plan / "parts/part_000/molecule_index.npy", local.astype(np.uint32))
    np.save(plan / "parts/part_000/setting_id.npy", setting_ids.astype(np.uint16))
    pd.DataFrame(settings, columns=["adduct", "instrument", "collision_energy"]).rename_axis(
        "setting_id"
    ).to_csv(plan / "settings.tsv", sep="\t")
    rows = len(molecules)
    starts = range(0, rows, WORK_ROWS)
    manifest = {
        "schema_version": 1,
        "kind": "glacier_fixed_pretraining_plan",
        "plan_signature": f"{dataset_name}/{output.name}",
        "dataset_name": dataset_name,
        "conditioning": {"kind": "none"},
        "settings_path": "plan/settings.tsv",
        "catalog_parts": [{"source": "plan/catalog.h5"}],
        "physical_predictions": rows,
        "work_units": [
            {"work_id": i, "part_index": 0, "start": s, "end": min(rows, s + WORK_ROWS),
             "rows": min(rows, s + WORK_ROWS) - s}
            for i, s in enumerate(starts)
        ],
    }
    write_json_atomic(plan / "manifest.json", manifest)
    print(f"{output}: {rows:,} spectra of {len(unique):,} molecules", flush=True)
    return manifest


def _sparse_rows(predictions: list[Simulation | None], peaks: int):
    """Top-``peaks`` peaks by intensity with packed little-endian atom masks."""

    rows = len(predictions)
    masses = np.zeros((rows, peaks), dtype=np.float32)
    intensities = np.zeros((rows, peaks), dtype=np.float32)
    masks = np.zeros((rows, peaks, 8 * MASK_WORDS), dtype=np.uint8)
    counts = np.zeros(rows, dtype=np.uint8)
    for row, prediction in enumerate(predictions):
        if prediction is None:
            # A non-finite mass makes the MIST converter drop this row.
            masses[row, 0], counts[row] = np.nan, 1
            continue
        top = prediction.top(peaks)
        count = len(top.mz)
        masses[row, :count] = top.mz
        intensities[row, :count] = top.intensity
        packed = np.packbits(top.fragments, axis=1, bitorder="little")
        masks[row, :count, : packed.shape[1]] = packed
        counts[row] = count
    return masses, intensities, masks.view("<u8"), counts


def predict_plan(
    simulation: Path, checkpoint: Path, *, shard: int, num_shards: int, batch_size: int, device: str
) -> None:
    """Predict the work units ``work_id % num_shards == shard`` of a plan."""

    from mist.glacier.predict import load_glacier

    plan = json.loads((simulation / "plan/manifest.json").read_text())
    settings = pd.read_csv(simulation / plan["settings_path"], sep="\t", keep_default_na=False)
    with h5py.File(simulation / "plan/catalog.h5", "r") as handle:
        payload, offsets = handle["smiles_bytes"][:].tobytes(), handle["smiles_offsets"][:]
    molecule_index = np.load(simulation / "plan/parts/part_000/molecule_index.npy", mmap_mode="r")
    setting_id = np.load(simulation / "plan/parts/part_000/setting_id.npy", mmap_mode="r")
    model = load_glacier(checkpoint, device)
    for unit in plan["work_units"]:
        if unit["work_id"] % num_shards != shard:
            continue
        rows = range(unit["start"], unit["end"])
        predictions = []
        for begin in range(rows.start, rows.stop, batch_size):
            block = range(begin, min(rows.stop, begin + batch_size))
            molecules = molecule_index[block.start : block.stop]
            chosen = settings.iloc[setting_id[block.start : block.stop]]
            smiles = [payload[offsets[m] : offsets[m + 1]].decode() for m in molecules]
            conditions = [Condition(a, i, float(e)) for a, i, e in
                          zip(chosen["adduct"], chosen["instrument"], chosen["collision_energy"])]
            predictions += predict(model, smiles, conditions, device)
        final = simulation / "predictions" / f"work_{unit['work_id']:06d}"
        stage = final.with_name(final.name + ".partial")
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
        for name, values in zip(
            ("masses", "intensities", "fragment_masks", "peak_counts"),
            _sparse_rows(predictions, TOP_PEAKS),
        ):
            np.save(stage / f"{name}.npy", values)
        write_json_atomic(stage / "manifest.json", {"plan_signature": plan["plan_signature"]})
        shutil.rmtree(final, ignore_errors=True)
        os.replace(stage, final)
        print(f"work {unit['work_id']}: {len(rows):,} spectra", flush=True)


def convert(simulation: Path, output: Path, *, conditioning: str, workers: int) -> dict:
    """Convert predictions to the MIST synthetic layout with the SOUR source contract.

    The MIST converter writes unconditioned manifests; the conditioning of the
    source contract is set afterwards.
    """

    args = argparse.Namespace(
        simulation=simulation, output=output, rank=0, world_size=1,
        workers=workers, max_peaks=10, mass_tolerance_da=2e-3,
    )
    build_simulated_cache.run_worker(args)
    build_simulated_cache.finalize_cache(simulation, output, workers)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["source_contract"]["conditioning"] = {"kind": conditioning}
    write_json_atomic(output / "manifest.json", manifest)
    return manifest


def query_relations(retrieval: Path, top_k: int):
    from sour.encoder.retrieval import read_rankings

    ranking = read_rankings(retrieval)
    counts = np.minimum(np.diff(ranking["offsets"]), top_k)
    take = np.concatenate([np.arange(o, o + c) for o, c in zip(ranking["offsets"], counts)])
    return (
        ranking["candidate_ids"][take],
        np.repeat(ranking["adducts"], counts),
        np.repeat(ranking["instruments"], counts),
    )


def neighbor_relations(neighbors: Path, top_k: int):
    data = np.load(neighbors)
    ids = data["neighbor_ids"][data["anchor_fingerprint"], :top_k]
    return (
        ids.ravel(),
        np.repeat(data["anchor_adducts"], ids.shape[1]),
        np.repeat(data["anchor_instruments"], ids.shape[1]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, source in (("plan-queries", "--retrieval"), ("plan-neighbors", "--neighbors")):
        command = commands.add_parser(name)
        command.add_argument(source, type=Path, required=True)
        command.add_argument("--library", type=Path, default=Path("data/pubchem/library"))
        command.add_argument("--dataset-name", choices=("msg_all", "canopus_all"), required=True)
        command.add_argument("--top-k", type=int, required=True)
        command.add_argument("--max-rows", type=int)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("predict")
    command.add_argument("--simulation", type=Path, required=True)
    command.add_argument("--glacier", type=Path, required=True)
    command.add_argument("--shard", type=int, default=0)
    command.add_argument("--num-shards", type=int, default=1)
    command.add_argument("--batch-size", type=int, default=128)
    command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    command = commands.add_parser("convert")
    command.add_argument("--simulation", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--conditioning", choices=("test_queries", "none"), required=True)
    command.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.command.startswith("plan"):
        if args.command == "plan-queries":
            relations = query_relations(args.retrieval, args.top_k)
        else:
            relations = neighbor_relations(args.neighbors, args.top_k)
        molecules, setting_ids, settings = build_plan(*relations)
        keep = subsample_rows(len(molecules), args.max_rows, args.seed)
        write_plan(
            args.output, Library(args.library), molecules[keep], setting_ids[keep],
            settings, args.dataset_name,
        )
    elif args.command == "predict":
        predict_plan(
            args.simulation, args.glacier, shard=args.shard, num_shards=args.num_shards,
            batch_size=args.batch_size, device=args.device,
        )
    else:
        manifest = convert(args.simulation, args.output, conditioning=args.conditioning, workers=args.workers)
        print(f"{args.output}: {manifest['rows']:,} spectra, {manifest['molecules']:,} molecules")


if __name__ == "__main__":
    main()
