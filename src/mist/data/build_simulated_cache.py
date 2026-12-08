"""Convert fixed GLACIER synthetic spectra into an annotated MIST training cache.

The cache keeps, next to the MIST inputs, the source molecule, the simulation
condition and the full predicted spectrum with the fragment behind each peak::

    manifest.json
    molecules.h5      smiles, inchikey, formula             (row = molecule)
    conditions.tsv    adduct, instrument, collision_energy  (row = condition)
    parts/part_XXXX/
        form_vec ion_vec intens peak_type lengths instruments fingerprints
        molecule condition num_peaks peak_mz peak_intensity fragment_mask compact_peak

``fragment_mask`` holds little-endian bitmaps over the RDKit heavy-atom indices
of the molecule's SMILES; ``compact_peak`` gives the predicted peak behind each
model input peak (-1 for padding). Each rank converts its share of the work
units into ``work/``; finalization shuffles all rows with a fixed seed and
writes the parts.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from mist.data.atlas import (
    ROOT_ION_NAMES,
    AtlasFeatureError,
    decode_packed_strings,
    morgan4096_packed,
    recover_spectrum,
)
from mist.data.compact import COMPACT_SCHEMA_VERSION
from mist.data.simulation_utils import (
    SimulationPlanError,
    load_plan_manifest,
    normalize_glacier_smiles,
    stable_json_hash,
    write_json_atomic,
)
from mist.utils.chem_utils import get_instr_idx

FINGERPRINT = "Morgan radius=2 fpSize=4096 includeChirality=false"
PART_ROWS = 1_000_000
SHUFFLE_SEED = 20261114
MAX_FORMULA_COUNT = 254
MIST_ARRAYS = (
    "form_vec",
    "ion_vec",
    "intens",
    "peak_type",
    "lengths",
    "instruments",
    "fingerprints",
)
PEAK_ARRAYS = ("num_peaks", "peak_mz", "peak_intensity", "fragment_mask", "compact_peak")

_CONTEXT: dict[str, Any] = {}


def _worker_init(context: dict[str, Any]) -> None:
    global _CONTEXT
    _CONTEXT = context


def _fingerprint(index: int) -> tuple[int, np.ndarray | None]:
    smiles = _CONTEXT["smiles"][index]
    if smiles is None:
        return index, None
    try:
        return index, morgan4096_packed(smiles)
    except AtlasFeatureError:
        return index, None


def _recover(index: int):
    context = _CONTEXT
    molecule = int(context["inverse"][index])
    smiles = context["smiles"][molecule]
    if smiles is None:
        return index, None
    count = int(context["peak_counts"][index])
    try:
        recovered = recover_spectrum(
            smiles=smiles,
            root_formula=context["formulas"][molecule].rstrip("+-"),
            root_ion_index=int(context["root_ions"][index]),
            peak_mz=context["masses"][index, :count],
            intensities=context["intensities"][index, :count],
            mask_words=context["masks"][index, :count],
            max_peaks=context["max_peaks"],
            mass_tolerance_da=context["mass_tolerance_da"],
        )
    except AtlasFeatureError:
        return index, None
    if int(recovered.form_vec.max()) > MAX_FORMULA_COUNT:
        return index, None
    return index, recovered


def _read_catalog(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as handle:
        catalog = {
            name: handle[name][:]
            for name in ("smiles_bytes", "smiles_offsets", "formula_bytes", "formula_offsets")
        }
        if "inchikey" in handle:
            catalog["inchikey"] = handle["inchikey"][:]
    return catalog


def _read_settings(simulation: Path, plan: dict) -> list[dict[str, str]]:
    with (simulation / plan["settings_path"]).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _select_work_units(manifest: dict, rank: int, world_size: int) -> list[dict]:
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"invalid rank/world size: {rank}/{world_size}")
    lanes = [[] for _ in range(world_size)]
    lane_rows = [0] * world_size
    for unit in sorted(
        manifest["work_units"], key=lambda item: (-int(item["rows"]), int(item["work_id"]))
    ):
        owner = min(range(world_size), key=lambda value: (lane_rows[value], value))
        lanes[owner].append(unit)
        lane_rows[owner] += int(unit["rows"])
    return sorted(lanes[rank], key=lambda item: int(item["work_id"]))


def _build_work_unit(
    *,
    simulation: Path,
    output: Path,
    plan: dict,
    unit: dict,
    settings: list[dict[str, str]],
    workers: int,
    max_peaks: int,
    mass_tolerance_da: float,
    cache_signature: str,
) -> dict:
    work_id = int(unit["work_id"])
    final = output / "work" / f"work_{work_id:06d}"
    if (final / "manifest.json").is_file():
        manifest = json.loads((final / "manifest.json").read_text())
        if manifest.get("cache_signature") != cache_signature:
            raise SimulationPlanError(f"incompatible existing work unit: {final}")
        return manifest

    rows = int(unit["rows"])
    part_index = int(unit["part_index"])
    plan_part = simulation / "plan" / "parts" / f"part_{part_index:03d}"
    start, end = int(unit["start"]), int(unit["end"])
    molecule_ids = np.asarray(
        np.load(plan_part / "molecule_index.npy", mmap_mode="r")[start:end], dtype=np.uint32
    )
    setting_ids = np.asarray(
        np.load(plan_part / "setting_id.npy", mmap_mode="r")[start:end], dtype=np.uint16
    )
    if not len(molecule_ids) == len(setting_ids) == rows:
        raise SimulationPlanError(f"plan rows are misaligned for work {work_id}")

    catalog = _read_catalog(simulation / plan["catalog_parts"][part_index]["source"])
    unique_molecules, inverse = np.unique(molecule_ids, return_inverse=True)
    smiles: list[str | None] = []
    for raw in decode_packed_strings(
        catalog["smiles_bytes"], catalog["smiles_offsets"], unique_molecules
    ):
        try:
            smiles.append(normalize_glacier_smiles(raw))
        except SimulationPlanError:
            smiles.append(None)
    formulas = decode_packed_strings(
        catalog["formula_bytes"], catalog["formula_offsets"], unique_molecules
    )

    root_ions = np.empty(rows, dtype=np.uint8)
    instruments = np.empty(rows, dtype=np.uint8)
    for setting_id in np.unique(setting_ids):
        positions = setting_ids == setting_id
        setting = settings[int(setting_id)]
        if setting["adduct"] not in ROOT_ION_NAMES:
            raise SimulationPlanError(f"unsupported MIST root ion {setting['adduct']!r}")
        root_ions[positions] = ROOT_ION_NAMES.index(setting["adduct"])
        instruments[positions] = get_instr_idx(setting["instrument"])

    prediction = simulation / "predictions" / f"work_{work_id:06d}"
    prediction_manifest = json.loads((prediction / "manifest.json").read_text())
    if prediction_manifest.get("plan_signature") != plan["plan_signature"]:
        raise SimulationPlanError(f"prediction does not match simulation plan: {prediction}")
    masses = np.load(prediction / "masses.npy", mmap_mode="r")
    intensities = np.load(prediction / "intensities.npy", mmap_mode="r")
    masks = np.load(prediction / "fragment_masks.npy", mmap_mode="r")
    peak_counts = np.load(prediction / "peak_counts.npy", mmap_mode="r")
    if len(masses) != rows:
        raise SimulationPlanError(f"prediction rows differ for work {work_id}")
    if masses.shape[1] > np.iinfo(np.int8).max:
        raise SimulationPlanError(f"more than 127 predicted peaks in work {work_id}")

    started = time.time()
    width = max_peaks + 1
    form_vec = np.zeros((rows, width, 18), dtype=np.int16)
    ion_vec = np.zeros((rows, width), dtype=np.uint8)
    intens = np.zeros((rows, width), dtype=np.float16)
    peak_type = np.zeros((rows, width), dtype=np.uint8)
    lengths = np.zeros(rows, dtype=np.uint8)
    compact_peak = np.full((rows, max_peaks), -1, dtype=np.int8)
    recovered_rows = np.zeros(rows, dtype=bool)
    fingerprints = np.zeros((len(smiles), 512), dtype=np.uint8)
    fingerprinted = np.zeros(len(smiles), dtype=bool)
    context = {
        "smiles": smiles,
        "formulas": formulas,
        "inverse": inverse,
        "root_ions": root_ions,
        "masses": masses,
        "intensities": intensities,
        "masks": masks,
        "peak_counts": peak_counts,
        "max_peaks": max_peaks,
        "mass_tolerance_da": mass_tolerance_da,
    }
    with mp.get_context("fork").Pool(
        processes=workers, initializer=_worker_init, initargs=(context,)
    ) as pool:
        for index, fingerprint in pool.imap_unordered(
            _fingerprint, range(len(smiles)), chunksize=64
        ):
            if fingerprint is not None:
                fingerprints[index] = fingerprint
                fingerprinted[index] = True
        for index, recovered in pool.imap_unordered(_recover, range(rows), chunksize=256):
            if recovered is None:
                continue
            form_vec[index] = recovered.form_vec
            ion_vec[index] = recovered.ion_vec
            intens[index] = recovered.intens
            peak_type[index] = recovered.peak_type
            lengths[index] = recovered.length
            compact_peak[index, : len(recovered.peak_indices)] = recovered.peak_indices
            recovered_rows[index] = True
    keep = np.flatnonzero(recovered_rows & fingerprinted[inverse])

    stage = final.parent / f".{final.name}.{os.getpid()}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)

    def save(name: str, values: np.ndarray) -> None:
        np.save(stage / f"{name}.npy", np.ascontiguousarray(values), allow_pickle=False)

    save("form_vec", form_vec[keep])
    save("ion_vec", ion_vec[keep])
    save("intens", intens[keep])
    save("peak_type", peak_type[keep])
    save("lengths", lengths[keep])
    save("instruments", instruments[keep])
    save("fingerprints", fingerprints[inverse[keep]])
    save("compact_peak", compact_peak[keep])
    save("molecule_index", molecule_ids[keep])
    save("setting_id", setting_ids[keep])
    save("num_peaks", np.asarray(peak_counts)[keep].astype(np.uint8))
    for name, source, dtype in (
        ("peak_mz", masses, np.float32),
        ("peak_intensity", intensities, np.float32),
        ("fragment_mask", masks, np.uint64),
    ):
        target = np.lib.format.open_memmap(
            stage / f"{name}.npy", mode="w+", dtype=dtype, shape=(len(keep), *source.shape[1:])
        )
        for chunk in range(0, len(keep), 65_536):
            selected = keep[chunk : chunk + 65_536]
            target[chunk : chunk + len(selected)] = source[selected]
        target.flush()
        del target
    manifest = {
        "schema_version": COMPACT_SCHEMA_VERSION,
        "cache_signature": cache_signature,
        "work_unit": unit,
        "rows": int(len(keep)),
        "source_rows": rows,
        "max_peaks": max_peaks,
        "elapsed_seconds": time.time() - started,
    }
    write_json_atomic(stage / "manifest.json", manifest)
    os.replace(stage, final)
    return manifest


def run_worker(args: argparse.Namespace) -> None:
    simulation = args.simulation.resolve()
    output = args.output.resolve()
    plan = load_plan_manifest(simulation)
    units = _select_work_units(plan, args.rank, args.world_size)
    settings = _read_settings(simulation, plan)
    cache_signature = stable_json_hash(
        {
            "simulation_plan_signature": plan["plan_signature"],
            "max_peaks": args.max_peaks,
            "mass_tolerance_da": args.mass_tolerance_da,
        }
    )
    for sequence, unit in enumerate(units, start=1):
        result = _build_work_unit(
            simulation=simulation,
            output=output,
            plan=plan,
            unit=unit,
            settings=settings,
            workers=args.workers,
            max_peaks=args.max_peaks,
            mass_tolerance_da=args.mass_tolerance_da,
            cache_signature=cache_signature,
        )
        print(
            f"rank {args.rank}/{args.world_size}: {sequence}/{len(units)} "
            f"work={int(unit['work_id']):06d} rows={result['rows']:,}/{result['source_rows']:,}",
            flush=True,
        )


def _padded(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if values.shape[1:] == shape:
        return values
    output = np.zeros((len(values), *shape), dtype=values.dtype)
    output[(slice(None), *(slice(0, size) for size in values.shape[1:]))] = values
    return output


def _write_part(part: int) -> int:
    context = _CONTEXT
    output = context["output"]
    final = output / "parts" / f"part_{part:04d}"
    if final.is_dir():
        return part
    selected = context["part_rows"][part]
    rows = len(selected)
    destination = context["position"][selected] - part * PART_ROWS
    sources, local = context["source"][selected], context["local"][selected]
    stage = output / "parts" / f".part_{part:04d}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    arrays = {}
    for name, (shape, dtype) in context["layout"].items():
        arrays[name] = np.lib.format.open_memmap(
            stage / f"{name}.npy", mode="w+", dtype=dtype, shape=(rows, *shape)
        )
    for source in np.unique(sources):
        members = np.flatnonzero(sources == source)
        order = np.argsort(local[members])
        source_rows, target_rows = local[members][order], destination[members][order]
        directory = context["work"][int(source)]
        for name, (shape, _) in context["layout"].items():
            values = np.load(directory / f"{name}.npy", mmap_mode="r")[source_rows]
            arrays[name][target_rows] = _padded(values, shape)
    for values in arrays.values():
        values.flush()
    arrays.clear()
    for name in ("molecule", "condition"):
        values = np.empty(rows, dtype=context[name].dtype)
        values[destination] = context[name][selected]
        np.save(stage / f"{name}.npy", values)
    os.replace(stage, final)
    return part


def finalize_cache(simulation: Path, output: Path, workers: int = 1) -> dict:
    """Assemble the shuffled cache after every planned work unit is complete."""

    simulation, output = simulation.resolve(), output.resolve()
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text())
    plan = load_plan_manifest(simulation)
    dataset_name = plan.get("dataset_name")
    if dataset_name not in {"msg_all", "canopus_all"}:
        raise SimulationPlanError("simulation plan requires dataset_name=msg_all or canopus_all")
    if plan.get("conditioning") != {"kind": "none"}:
        raise SimulationPlanError("simulation must be unconditioned")
    units = sorted(plan["work_units"], key=lambda unit: int(unit["work_id"]))
    work = [output / "work" / f"work_{int(unit['work_id']):06d}" for unit in units]
    manifests = [json.loads((path / "manifest.json").read_text()) for path in work]
    if len({manifest["cache_signature"] for manifest in manifests}) != 1:
        raise SimulationPlanError("work units mix incompatible conversion settings")
    if sum(manifest["source_rows"] for manifest in manifests) != int(
        plan["physical_predictions"]
    ):
        raise SimulationPlanError("work unit rows differ from the simulation plan")
    max_peaks = int(manifests[0]["max_peaks"])
    settings = _read_settings(simulation, plan)

    molecule_ids: dict[str, int] = {}
    molecules: list[tuple[str, str, str]] = []
    condition_ids: dict[tuple[str, str, float], int] = {}
    conditions: list[tuple[str, str, float]] = []
    molecule_columns, condition_columns = [], []
    catalog_index, catalog = None, None
    for unit, path in zip(units, work):
        if int(unit["part_index"]) != catalog_index:
            catalog_index = int(unit["part_index"])
            catalog = _read_catalog(simulation / plan["catalog_parts"][catalog_index]["source"])
        indices = np.load(path / "molecule_index.npy")
        unique, inverse = np.unique(indices, return_inverse=True)
        raw_smiles = decode_packed_strings(
            catalog["smiles_bytes"], catalog["smiles_offsets"], unique
        )
        formulas = decode_packed_strings(
            catalog["formula_bytes"], catalog["formula_offsets"], unique
        )
        mapped = np.empty(len(unique), dtype=np.uint32)
        for position, (molecule, raw, formula) in enumerate(zip(unique, raw_smiles, formulas)):
            smiles = normalize_glacier_smiles(raw)
            if smiles not in molecule_ids:
                molecule_ids[smiles] = len(molecules)
                inchikey = (
                    bytes(catalog["inchikey"][molecule]).rstrip(b"\0").decode()
                    if "inchikey" in catalog
                    else ""
                )
                molecules.append((smiles, inchikey, formula))
            mapped[position] = molecule_ids[smiles]
        molecule_columns.append(mapped[inverse])

        setting_ids = np.load(path / "setting_id.npy")
        column = np.empty(len(setting_ids), dtype=np.uint16)
        for setting_id in np.unique(setting_ids):
            setting = settings[int(setting_id)]
            key = (
                setting["adduct"],
                setting["instrument"],
                float(setting.get("collision_energy") or "nan"),
            )
            if key not in condition_ids:
                condition_ids[key] = len(conditions)
                conditions.append(key)
            column[setting_ids == setting_id] = condition_ids[key]
        condition_columns.append(column)

    row_counts = np.asarray([manifest["rows"] for manifest in manifests], dtype=np.int64)
    total = int(row_counts.sum())
    position = np.random.default_rng(SHUFFLE_SEED).permutation(total)
    part_of_row = position // PART_ROWS
    part_rows = np.split(
        np.argsort(part_of_row, kind="stable"), np.cumsum(np.bincount(part_of_row))[:-1]
    )

    reference = {
        name: np.load(work[0] / f"{name}.npy", mmap_mode="r")
        for name in (*MIST_ARRAYS, *PEAK_ARRAYS)
    }
    layout = {name: (values.shape[1:], values.dtype) for name, values in reference.items()}
    del reference
    peak_capacity = max(
        np.load(path / "peak_mz.npy", mmap_mode="r").shape[1] for path in work
    )
    mask_words = max(
        np.load(path / "fragment_mask.npy", mmap_mode="r").shape[2] for path in work
    )
    for name in ("peak_mz", "peak_intensity"):
        layout[name] = ((peak_capacity,), layout[name][1])
    layout["fragment_mask"] = ((peak_capacity, mask_words), layout["fragment_mask"][1])

    with h5py.File(output / ".molecules.h5.partial", "w") as handle:
        text = h5py.string_dtype()
        for column, name in enumerate(("smiles", "inchikey", "formula")):
            handle.create_dataset(name, data=[row[column] for row in molecules], dtype=text)
    os.replace(output / ".molecules.h5.partial", output / "molecules.h5")
    with (output / ".conditions.tsv.partial").open("w") as handle:
        handle.write("condition\tadduct\tinstrument\tcollision_energy\n")
        for index, (adduct, instrument, energy) in enumerate(conditions):
            handle.write(f"{index}\t{adduct}\t{instrument}\t{energy:g}\n")
    os.replace(output / ".conditions.tsv.partial", output / "conditions.tsv")

    context = {
        "output": output,
        "work": work,
        "layout": layout,
        "part_rows": part_rows,
        "position": position,
        "source": np.repeat(np.arange(len(work), dtype=np.uint32), row_counts),
        "local": np.concatenate([np.arange(rows, dtype=np.int64) for rows in row_counts]),
        "molecule": np.concatenate(molecule_columns),
        "condition": np.concatenate(condition_columns),
    }
    with mp.get_context("fork").Pool(
        processes=max(1, min(workers, len(part_rows))),
        initializer=_worker_init,
        initargs=(context,),
    ) as pool:
        for part in pool.imap_unordered(_write_part, range(len(part_rows))):
            print(f"part {part:04d} written", flush=True)

    result = {
        "schema_version": COMPACT_SCHEMA_VERSION,
        "kind": "simulated_spectrum",
        "dataset_name": dataset_name,
        "split": "train",
        "source_contract": {
            "schema_version": 1,
            "source_type": "simulated",
            "dataset_name": dataset_name,
            "split": "train",
            "conditioning": {"kind": "none"},
        },
        "fingerprint": FINGERPRINT,
        "max_peaks": max_peaks,
        "rows": total,
        "molecules": len(molecules),
        "parts": [
            {"path": f"parts/part_{part:04d}", "rows": len(rows)}
            for part, rows in enumerate(part_rows)
        ],
    }
    write_json_atomic(manifest_path, result)
    shutil.rmtree(output / "work")
    return result


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-peaks", type=int, default=10)
    parser.add_argument("--mass-tolerance-da", type=float, default=2e-3)
    parser.add_argument("--finalize-only", action="store_true")
    return parser


def main() -> None:
    args = get_parser().parse_args()
    if args.workers < 1 or not 1 <= args.max_peaks <= 254:
        raise ValueError("workers must be positive and max-peaks must be between 1 and 254")
    if not args.finalize_only:
        run_worker(args)
    if args.finalize_only or args.world_size == 1:
        print(json.dumps(finalize_cache(args.simulation, args.output, args.workers), indent=2))


if __name__ == "__main__":
    main()
