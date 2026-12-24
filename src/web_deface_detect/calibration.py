"""Probability calibration (Guo et al., ICML 2017) and split conformal prediction (Angelopoulos & Bates, 2023).

All calculations are pure NumPy with zero scipy/scikit-learn dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def _stable_softmax_2d(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        shifted = arr - np.max(arr)
        exp = np.exp(shifted)
        return exp / np.sum(exp)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def apply_temperature_scaling(logits: Any, temperature: float) -> np.ndarray:
    """Apply positive temperature scaling T to raw logits and return calibrated softmax probabilities."""
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"Temperature must be finite and > 0, got {temperature!r}")
    arr = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Logits contain NaN or Inf values")
    return _stable_softmax_2d(arr / temp)


def _mean_nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probs = apply_temperature_scaling(logits, temperature)
    idx = np.arange(labels.shape[0])
    chosen = np.clip(probs[idx, labels], 1e-15, 1.0)
    return float(-np.mean(np.log(chosen)))


def fit_temperature(
    logits: Any,
    labels: Any,
    *,
    t_min: float = 0.05,
    t_max: float = 15.0,
    n_grid: int = 120,
    n_refine: int = 40,
) -> float:
    """Fit optimal temperature T > 0 minimizing validation NLL via log-space grid + golden-section search."""
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty logits (N, C), got shape {x.shape}")
    if y.shape != (x.shape[0],):
        raise ValueError(f"Labels shape {y.shape} does not match logits batch {x.shape[0]}")
    if np.any(y < 0) or np.any(y >= x.shape[1]):
        raise ValueError(f"Labels must be in [0, {x.shape[1] - 1}]")
    if t_min <= 0.0 or t_max <= t_min:
        raise ValueError("Require 0 < t_min < t_max")

    log_min = math.log(t_min)
    log_max = math.log(t_max)
    grid = np.linspace(log_min, log_max, n_grid)
    losses = [_mean_nll(x, y, math.exp(float(lg))) for lg in grid]
    best_idx = int(np.argmin(losses))

    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(n_grid - 1, best_idx + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _mean_nll(x, y, math.exp(c))
    fd = _mean_nll(x, y, math.exp(d))

    for _ in range(n_refine):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = _mean_nll(x, y, math.exp(c))
        else:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = _mean_nll(x, y, math.exp(d))

    best_log_t = 0.5 * (lo + hi)
    return float(math.exp(best_log_t))


def compute_ece(probs: Any, labels: Any, *, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins (Guo et al., ICML 2017)."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty probs (N, C), got shape {p.shape}")
    if y.shape != (p.shape[0],):
        raise ValueError(f"Labels shape {y.shape} does not match probs batch {p.shape[0]}")

    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    n = float(p.shape[0])
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for idx in range(n_bins):
        low = edges[idx]
        high = edges[idx + 1]
        if idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        bin_acc = float(np.mean(accuracies[in_bin]))
        bin_conf = float(np.mean(confidences[in_bin]))
        ece += (count / n) * abs(bin_acc - bin_conf)
    return float(max(0.0, min(1.0, ece)))


@dataclass
class SplitConformalClassifier:
    """Finite-sample split conformal classifier with abstention (Angelopoulos & Bates, 2023)."""

    alpha: float = 0.05
    qhat: float | None = None
    num_classes: int | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha!r}")
        if self.qhat is not None:
            qh = float(self.qhat)
            if not math.isfinite(qh) or qh < 0.0 or qh > 1.0:
                raise ValueError(f"qhat must be in [0, 1], got {self.qhat!r}")
            self.qhat = qh

    def fit(self, cal_probs: Any, cal_labels: Any) -> float:
        """Calibrate nonconformity quantile qhat using s_i = 1 - p(y_i | x_i)."""
        p = np.asarray(cal_probs, dtype=np.float64)
        y = np.asarray(cal_labels, dtype=np.int64)
        if p.ndim != 2 or p.shape[0] == 0:
            raise ValueError(f"Expected 2D non-empty cal_probs (N, C), got shape {p.shape}")
        if y.shape != (p.shape[0],):
            raise ValueError(f"cal_labels shape {y.shape} does not match cal_probs batch {p.shape[0]}")
        if np.any(y < 0) or np.any(y >= p.shape[1]):
            raise ValueError(f"cal_labels must be in [0, {p.shape[1] - 1}]")

        n = int(p.shape[0])
        scores = 1.0 - p[np.arange(n), y]
        scores_sorted = np.sort(scores)
        rank = math.ceil((n + 1) * (1.0 - self.alpha))
        if rank >= n:
            self.qhat = 1.0
        elif rank <= 1:
            self.qhat = float(scores_sorted[0])
        else:
            self.qhat = float(scores_sorted[rank - 1])
        self.num_classes = int(p.shape[1])
        return self.qhat

    def predict_set(self, probs: Any) -> list[int]:
        """Return conformal prediction set {c : 1 - probs[c] <= qhat}."""
        if self.qhat is None:
            raise RuntimeError("SplitConformalClassifier must be fitted or given qhat before predict_set")
        p = np.asarray(probs, dtype=np.float64).ravel()
        if p.size == 0 or not np.all(np.isfinite(p)):
            raise ValueError("Invalid probability vector")
        return [int(i) for i, prob in enumerate(p) if (1.0 - float(prob)) <= self.qhat + 1e-12]

    def classify_with_abstention(self, probs: Any) -> tuple[list[int], bool, str | None]:
        """Return (prediction_set, abstain, reason_code) where abstention occurs if |set| != 1."""
        pred_set = self.predict_set(probs)
        if len(pred_set) == 0:
            return pred_set, True, "ML_CONFORMAL_EMPTY"
        if len(pred_set) > 1:
            return pred_set, True, "ML_CONFORMAL_AMBIGUOUS"
        return pred_set, False, None

    def empirical_coverage(self, test_probs: Any, test_labels: Any) -> tuple[float, float]:
        """Return (coverage_rate, abstain_rate) over a labeled test batch."""
        p = np.asarray(test_probs, dtype=np.float64)
        y = np.asarray(test_labels, dtype=np.int64)
        if p.ndim != 2 or p.shape[0] == 0:
            raise ValueError(f"Expected 2D non-empty test_probs (N, C), got shape {p.shape}")
        covered = 0
        abstained = 0
        for row, label in zip(p, y):
            pset, abst, _ = self.classify_with_abstention(row)
            if int(label) in pset:
                covered += 1
            if abst:
                abstained += 1
        n = float(p.shape[0])
        return covered / n, abstained / n
