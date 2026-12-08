"""Encoder error model Pi(z~ | z) for mid-training (Eq. 8, 14, 15; Appendix C.1)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

THRESHOLDS = np.linspace(0.07, 0.24, 20)
PSEUDOCOUNTS = (1.0, 5.0, 20.0, 100.0)
CLIP = 1e-6


@dataclass
class ErrorModel:
    """Per-threshold, per-bit retention (alpha) and false-positive (beta) probabilities, shape [R, d]."""

    alpha: np.ndarray
    beta: np.ndarray
    thresholds: np.ndarray
    pseudocount: float
    offsets_alpha: np.ndarray
    offsets_beta: np.ndarray

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            alpha=self.alpha.astype(np.float32),
            beta=self.beta.astype(np.float32),
            thresholds=self.thresholds.astype(np.float32),
            pseudocount=np.float64(self.pseudocount),
            offsets_alpha=self.offsets_alpha.astype(np.float64),
            offsets_beta=self.offsets_beta.astype(np.float64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ErrorModel":
        with np.load(path) as payload:
            return cls(
                alpha=payload["alpha"],
                beta=payload["beta"],
                thresholds=payload["thresholds"],
                pseudocount=float(payload["pseudocount"]),
                offsets_alpha=payload["offsets_alpha"],
                offsets_beta=payload["offsets_beta"],
            )

    @classmethod
    def packaged(cls, dataset: str) -> "ErrorModel":
        """Fitted model shipped with the package: ``msg`` or ``canopus``."""
        return cls.load(files("sour.decoder").joinpath(f"error_models/error_model_{dataset}.npz"))


class Perturber:
    """Sample z~ ~ Pi(. | z): keep z with probability rho, else draw r ~ Unif{1..R} and flip bits independently."""

    def __init__(self, model: ErrorModel, rho: float = 0.2):
        self.alpha = model.alpha
        self.beta = model.beta
        self.rho = rho

    def __call__(self, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        z = np.asarray(z, dtype=bool)
        if rng.random() < self.rho:
            return z.copy()
        r = rng.integers(len(self.alpha))
        on = np.where(z, self.alpha[r], self.beta[r])
        return rng.random(z.shape[0]) < on


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, CLIP, 1.0 - CLIP)
    return np.log(p) - np.log1p(-p)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def count_statistics(probabilities: np.ndarray, targets: np.ndarray, thresholds: np.ndarray) -> dict:
    """N+_j, N-_j and c+_rj, c-_rj of Eq. 14."""
    z = np.asarray(targets, dtype=bool)
    positives = z.sum(axis=0, dtype=np.int64)
    retained, added = [], []
    for tau in thresholds:
        predicted = probabilities >= tau
        retained.append(np.count_nonzero(predicted & z, axis=0))
        added.append(np.count_nonzero(predicted & ~z, axis=0))
    return {
        "positives": positives,
        "negatives": len(z) - positives,
        "retained": np.stack(retained),
        "added": np.stack(added),
    }


def smoothed_rates(stats: dict, pseudocount: float) -> tuple[np.ndarray, np.ndarray]:
    """Eq. 14: per-bit counts shrunk toward the pooled rates alpha_bar_r, beta_bar_r."""
    alpha_bar = stats["retained"].sum(axis=1) / stats["positives"].sum()
    beta_bar = stats["added"].sum(axis=1) / stats["negatives"].sum()
    alpha = (stats["retained"] + pseudocount * alpha_bar[:, None]) / (stats["positives"] + pseudocount)
    beta = (stats["added"] + pseudocount * beta_bar[:, None]) / (stats["negatives"] + pseudocount)
    return alpha, beta


def balanced_nll(probabilities, targets, thresholds, alpha, beta) -> float:
    """Equal average of active-bit and inactive-bit Bernoulli NLL over all thresholds."""
    z = np.asarray(targets, dtype=bool)
    positive, negative = [], []
    for r, tau in enumerate(thresholds):
        observed = probabilities >= tau
        p = np.clip(np.where(z, alpha[r], beta[r]), CLIP, 1.0 - CLIP)
        loss = -np.where(observed, np.log(p), np.log1p(-p))
        positive.append(loss[z].mean())
        negative.append(loss[~z].mean())
    return 0.5 * (float(np.mean(positive)) + float(np.mean(negative)))


def logit_offset(rates: np.ndarray, weights: np.ndarray, target: float, steps: int = 50) -> float:
    """Eq. 15: Delta such that the weighted mean of sigma(logit(rates) + Delta) equals the target, by bisection."""
    logits = _logit(rates)
    lower, upper = -12.0, 12.0
    for _ in range(steps):
        middle = 0.5 * (lower + upper)
        value = float((_sigmoid(logits + middle) * weights).sum() / weights.sum())
        lower, upper = (middle, upper) if value < target else (lower, middle)
    return 0.5 * (lower + upper)


def fit(train_probabilities, train_targets, val_probabilities, val_targets, thresholds=THRESHOLDS,
        pseudocounts=PSEUDOCOUNTS) -> tuple[ErrorModel, dict]:
    """Select nu on validation NLL, then calibrate threshold-specific logit offsets to validation rates."""
    stats = count_statistics(train_probabilities, train_targets, thresholds)
    nll = {nu: balanced_nll(val_probabilities, val_targets, thresholds, *smoothed_rates(stats, nu))
           for nu in pseudocounts}
    nu = min(nll, key=nll.get)
    alpha, beta = smoothed_rates(stats, nu)
    val = count_statistics(val_probabilities, val_targets, thresholds)
    w_pos, w_neg = val["positives"], val["negatives"]
    offsets_alpha, offsets_beta = [], []
    for r in range(len(thresholds)):
        target_alpha = val["retained"][r].sum() / w_pos.sum()
        target_beta = val["added"][r].sum() / w_neg.sum()
        offsets_alpha.append(logit_offset(alpha[r], w_pos, target_alpha))
        offsets_beta.append(logit_offset(beta[r], w_neg, target_beta))
    offsets_alpha, offsets_beta = np.asarray(offsets_alpha), np.asarray(offsets_beta)
    model = ErrorModel(
        alpha=_sigmoid(_logit(alpha) + offsets_alpha[:, None]),
        beta=_sigmoid(_logit(beta) + offsets_beta[:, None]),
        thresholds=np.asarray(thresholds),
        pseudocount=nu,
        offsets_alpha=offsets_alpha,
        offsets_beta=offsets_beta,
    )
    return model, {"pseudocount": nu, "validation_nll": {str(k): v for k, v in nll.items()},
                   "offsets_alpha": offsets_alpha.tolist(), "offsets_beta": offsets_beta.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the MIST^SOUR error model from train/val predictions.")
    parser.add_argument("--mist", type=Path, required=True, help="MIST^SOUR checkpoint")
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--val-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    from sour.fingerprints import predict_cache

    train = predict_cache(args.mist, args.train_cache, args.device, args.batch_size)
    val = predict_cache(args.mist, args.val_cache, args.device, args.batch_size)
    held_out = ~np.isin(val.structure_ids, train.structure_ids)  # D_val: structures not in D_real
    model, report = fit(train.probabilities, train.targets, val.probabilities[held_out], val.targets[held_out])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(json.dumps({"validation_spectra": int(held_out.sum()), **report}, indent=2))


if __name__ == "__main__":
    main()
