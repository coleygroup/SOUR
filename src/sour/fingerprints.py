"""MIST^SOUR fingerprint predictions for a compact spectrum cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mist.data.compact import CompactFeatureDataset, collate_compact
from mist.evaluate_scaled import _load_metadata
from mist.models.scaled_mist import ScaledMIST

THRESHOLD = 0.213


@dataclass
class Predictions:
    names: np.ndarray          # [N] spectrum names, cache row order
    structure_ids: np.ndarray  # [N] InChIKey-14 of the labelled structure
    probabilities: np.ndarray  # [N, 4096] float32
    targets: np.ndarray        # [N, 4096] uint8 Morgan fingerprints of the labelled structures


def load_mist(checkpoint: str | Path, device: str | torch.device) -> ScaledMIST:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ScaledMIST(**state["config"]["model"])
    model.load_state_dict(state["ema_model"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_cache(
    checkpoint: str | Path,
    cache: str | Path,
    device: str = "cuda",
    batch_size: int = 512,
    num_workers: int = 4,
) -> Predictions:
    """Run MIST^SOUR over every row of a compact cache."""
    model = load_mist(checkpoint, device)
    dataset = CompactFeatureDataset(cache)
    names, structure_ids = _load_metadata(dataset)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_compact
    )
    probabilities, targets = [], []
    for batch in loader:
        targets.append(batch["targets"].numpy().astype(np.uint8))
        batch = {key: value.to(device) for key, value in batch.items()}
        output, _ = model(batch)
        probabilities.append(output.float().cpu().numpy())
    return Predictions(names, structure_ids, np.concatenate(probabilities), np.concatenate(targets))


def binarize(probabilities: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    return (np.asarray(probabilities) >= threshold).astype(np.uint8)
