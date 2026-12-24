"""Reproducible evaluation harness with leakage checks, validation tuning, and calibration metrics."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .calibration import (
    SplitConformalClassifier,
    apply_temperature_scaling,
    compute_ece,
    fit_temperature,
)
from .compare import compute_dhash, hamming_distance


class LeakageError(ValueError):
    """Raised when evaluation splits violate site-disjoint, temporal, or near-duplicate constraints."""

    def __init__(self, message: str, *, details: list[str] | None = None) -> None:
        super().__init__(message)
        self.reason_code = "SPLIT_LEAKAGE_DETECTED"
        self.details = list(details or ())


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    cleaned = str(ts).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def _extract_dhash(record: dict[str, Any]) -> int | None:
    raw = record.get("dhash")
    if raw is not None:
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str) and raw.strip():
            s = raw.strip().lower()
            return int(s, 16) if not s.startswith("0x") else int(s, 16)
    img_path = record.get("image_path")
    if img_path:
        p = Path(str(img_path))
        if p.exists():
            with Image.open(p) as img:
                return compute_dhash(img)
    return None


def _load_manifest(manifest_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation manifest not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sp = str(row.get("split", "")).lower()
            if sp not in splits:
                raise ValueError(f"Invalid split name in JSONL manifest: {sp!r}")
            splits[sp].append(row)
        return splits

    data = json.loads(text)
    if "splits" in data and isinstance(data["splits"], dict):
        raw_splits = data["splits"]
    else:
        raw_splits = data
    return {
        "train": list(raw_splits.get("train") or ()),
        "val": list(raw_splits.get("val") or ()),
        "test": list(raw_splits.get("test") or ()),
    }


def validate_no_split_leakage(
    splits: dict[str, list[dict[str, Any]]],
    *,
    near_dup_max_distance: int = 4,
    enforce_temporal: bool = True,
) -> dict[str, Any]:
    """Verify strict site-disjointness, temporal ordering, and near-duplicate dHash isolation."""
    split_names = ("train", "val", "test")
    violations: list[str] = []

    # 1. Site-disjointness
    sites_by_split: dict[str, set[str]] = {
        sp: {str(r["site_id"]) for r in splits.get(sp, ()) if r.get("site_id")}
        for sp in split_names
    }
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = sorted(sites_by_split[s1] & sites_by_split[s2])
            if overlap:
                violations.append(f"SITE_OVERLAP({s1},{s2}): {overlap[:10]}")

    # 2. Temporal ordering (train <= val <= test) when timestamps are present
    if enforce_temporal:
        ordered_pairs = (("train", "val"), ("val", "test"), ("train", "test"))
        ts_by_split: dict[str, list[datetime]] = {}
        for sp in split_names:
            parsed = [dt for r in splits.get(sp, ()) if (dt := _parse_iso(r.get("timestamp_utc"))) is not None]
            ts_by_split[sp] = parsed
        for earlier, later in ordered_pairs:
            if ts_by_split[earlier] and ts_by_split[later]:
                max_early = max(ts_by_split[earlier])
                min_late = min(ts_by_split[later])
                if max_early > min_late:
                    violations.append(
                        f"TEMPORAL_OVERLAP({earlier},{later}): {max_early.isoformat()} > {min_late.isoformat()}"
                    )

    # 3. Cross-split perceptual near-duplicate dHash check
    hashes_by_split: dict[str, list[tuple[str, int]]] = {}
    for sp in split_names:
        collected: list[tuple[str, int]] = []
        for idx, r in enumerate(splits.get(sp, ())):
            dh = _extract_dhash(r)
            if dh is not None:
                collected.append((str(r.get("sample_id", f"{sp}_{idx}")), dh))
        hashes_by_split[sp] = collected

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            for id1, h1 in hashes_by_split[s1]:
                for id2, h2 in hashes_by_split[s2]:
                    dist = hamming_distance(h1, h2)
                    if dist <= near_dup_max_distance:
                        violations.append(
                            f"NEAR_DUP_DHASH({s1}:{id1},{s2}:{id2}): dist={dist}<={near_dup_max_distance}"
                        )
                        if len(violations) >= 25:
                            break
                if len(violations) >= 25:
                    break

    if violations:
        raise LeakageError(
            f"SPLIT_LEAKAGE_DETECTED: {'; '.join(violations[:5])}",
            details=violations,
        )

    return {
        "site_disjoint": True,
        "temporal_ordered": enforce_temporal,
        "near_dup_max_distance": near_dup_max_distance,
        "split_counts": {sp: len(splits.get(sp, ())) for sp in split_names},
    }


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, fp


def _tune_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Tune scalar threshold strictly on validation split maximizing F1."""
    if scores.size == 0:
        return 0.5
    candidates = sorted(set([0.0, 0.25, 0.5, 0.75, 1.0, *[float(s) for s in scores]]))
    best_th = 0.5
    best_f1 = -1.0
    best_prec = -1.0
    for th in candidates:
        preds = (scores >= th).astype(np.int64)
        prec, _, f1, _ = _binary_metrics(labels, preds)
        if f1 > best_f1 or (math.isclose(f1, best_f1) and prec > best_prec):
            best_f1 = f1
            best_prec = prec
            best_th = th
    return float(best_th)


def _compute_site_days(records: list[dict[str, Any]]) -> float:
    explicit = sum(float(r.get("site_days", 0.0)) for r in records if r.get("site_days") is not None)
    if explicit > 0.0:
        return explicit
    pairs: set[tuple[str, str]] = set()
    for r in records:
        site = str(r.get("site_id", "unknown"))
        dt = _parse_iso(r.get("timestamp_utc"))
        day = dt.date().isoformat() if dt else "unknown"
        pairs.add((site, day))
    return float(max(1, len(pairs)))


def _compute_latency_stats(records: list[dict[str, Any]]) -> dict[str, float | None]:
    vals = [
        float(r["detection_latency_ms"])
        for r in records
        if r.get("detection_latency_ms") is not None
    ]
    if not vals:
        return {"mean_ms": None, "p95_ms": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _evaluate_mode(
    *,
    test_records: list[dict[str, Any]],
    test_labels: np.ndarray,
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_scores: np.ndarray,
    test_probs: np.ndarray | None = None,
    conformal: SplitConformalClassifier | None = None,
    site_days: float,
    inconclusive_rate: float,
    latency: dict[str, float | None],
) -> dict[str, Any]:
    th = _tune_threshold(val_scores, val_labels)
    preds = (test_scores >= th).astype(np.int64)
    precision, recall, f1, fp = _binary_metrics(test_labels, preds)

    ece_val: float | None = None
    conf_cov: float | None = None
    conf_abst: float | None = None
    if test_probs is not None:
        ece_val = round(compute_ece(test_probs, test_labels), 6)
        if conformal is not None and conformal.qhat is not None:
            cov, abst = conformal.empirical_coverage(test_probs, test_labels)
            conf_cov = round(cov, 6)
            conf_abst = round(abst, 6)

    return {
        "validation_threshold": round(th, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "ece": ece_val,
        "conformal_coverage": conf_cov,
        "conformal_abstain_rate": conf_abst,
        "false_positives_per_site_day": round(fp / max(site_days, 1e-9), 6),
        "inconclusive_rate": round(inconclusive_rate, 6),
        "detection_latency_ms": latency,
        "test_count": len(test_records),
    }


def _extract_ml_logits(records: list[dict[str, Any]]) -> np.ndarray | None:
    if not records or any(r.get("ml_logits") is None for r in records):
        return None
    return np.asarray([r["ml_logits"] for r in records], dtype=np.float64)


def evaluate_dataset(
    manifest_path: str | Path,
    *,
    alpha: float = 0.05,
    near_dup_max_distance: int = 4,
    enforce_temporal: bool = True,
    hybrid_ml_weight: float = 0.5,
) -> dict[str, Any]:
    """Validate splits for leakage, tune thresholds strictly on val, and evaluate on test."""
    splits = _load_manifest(manifest_path)
    leakage_report = validate_no_split_leakage(
        splits,
        near_dup_max_distance=near_dup_max_distance,
        enforce_temporal=enforce_temporal,
    )

    val_recs = splits["val"]
    test_recs = splits["test"]
    if not val_recs or not test_recs:
        raise ValueError("Evaluation manifest must contain non-empty 'val' and 'test' splits")

    val_labels = np.asarray([int(r["label"]) for r in val_recs], dtype=np.int64)
    test_labels = np.asarray([int(r["label"]) for r in test_recs], dtype=np.int64)

    val_base = np.asarray([float(r.get("baseline_score", 0.0)) for r in val_recs], dtype=np.float64)
    test_base = np.asarray([float(r.get("baseline_score", 0.0)) for r in test_recs], dtype=np.float64)

    site_days = _compute_site_days(test_recs)
    inc_rate = float(sum(1 for r in test_recs if r.get("inconclusive"))) / float(len(test_recs))
    latency = _compute_latency_stats(test_recs)

    modes: dict[str, Any] = {}
    modes["baseline_only"] = _evaluate_mode(
        test_records=test_recs,
        test_labels=test_labels,
        val_scores=val_base,
        val_labels=val_labels,
        test_scores=test_base,
        site_days=site_days,
        inconclusive_rate=inc_rate,
        latency=latency,
    )

    val_logits = _extract_ml_logits(val_recs)
    test_logits = _extract_ml_logits(test_recs)
    calibration_meta: dict[str, Any] = {"enabled": False}

    if val_logits is not None and test_logits is not None:
        raw_val_probs = apply_temperature_scaling(val_logits, 1.0)
        raw_test_probs = apply_temperature_scaling(test_logits, 1.0)
        raw_ece = compute_ece(raw_test_probs, test_labels)

        temp = fit_temperature(val_logits, val_labels)
        cal_val_probs = apply_temperature_scaling(val_logits, temp)
        cal_test_probs = apply_temperature_scaling(test_logits, temp)

        conformal = SplitConformalClassifier(alpha=alpha)
        qhat = conformal.fit(cal_val_probs, val_labels)

        # Positive class index is 1 (defaced)
        defaced_idx = 1 if cal_val_probs.shape[1] > 1 else 0
        val_ml_score = cal_val_probs[:, defaced_idx]
        test_ml_score = cal_test_probs[:, defaced_idx]

        modes["ml_only"] = _evaluate_mode(
            test_records=test_recs,
            test_labels=test_labels,
            val_scores=val_ml_score,
            val_labels=val_labels,
            test_scores=test_ml_score,
            test_probs=cal_test_probs,
            conformal=conformal,
            site_days=site_days,
            inconclusive_rate=inc_rate,
            latency=latency,
        )

        w_ml = max(0.0, min(1.0, float(hybrid_ml_weight)))
        val_hybrid = (1.0 - w_ml) * val_base + w_ml * val_ml_score
        test_hybrid = (1.0 - w_ml) * test_base + w_ml * test_ml_score
        modes["hybrid"] = _evaluate_mode(
            test_records=test_recs,
            test_labels=test_labels,
            val_scores=val_hybrid,
            val_labels=val_labels,
            test_scores=test_hybrid,
            test_probs=cal_test_probs,
            conformal=conformal,
            site_days=site_days,
            inconclusive_rate=inc_rate,
            latency=latency,
        )

        calibration_meta = {
            "enabled": True,
            "temperature": round(temp, 6),
            "uncalibrated_test_ece": round(raw_ece, 6),
            "calibrated_test_ece": modes["ml_only"]["ece"],
            "conformal_alpha": alpha,
            "conformal_qhat": round(qhat, 6),
            "val_uncalibrated_ece": round(compute_ece(raw_val_probs, val_labels), 6),
        }

    return {
        "schema_version": "1.0.0",
        "note": "EVALUATION_REPORT",
        "leakage_checks": leakage_report,
        "calibration": calibration_meta,
        "modes": modes,
    }
