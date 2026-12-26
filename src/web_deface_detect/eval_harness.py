"""Reproducible evaluation harness with strict schema checks, Protocol A/B leakage controls,
independent conformal calibration split support, incident-level metrics, and cluster bootstrap CIs.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from . import RULES_VERSION
from .calibration import (
    SplitConformalClassifier,
    apply_temperature_scaling,
    compute_ece,
    fit_temperature,
)
from .compare import compute_dhash, hamming_distance

EVAL_SCHEMA_VERSION = "2.0.0"
ALLOWED_SPLIT_NAMES: tuple[str, ...] = ("train", "val", "cal", "test")
ALLOWED_PROTOCOLS: frozenset[str] = frozenset(
    {"protocol_b_new_sites", "protocol_a_known_sites_future"}
)
ALLOWED_WRAPPER_KEYS: frozenset[str] = frozenset(
    {"splits", "schema_version", "protocol", "description", "metadata", "note"}
)
EXCHANGEABILITY_NOTE = (
    "Split conformal coverage requires exchangeable (cal, test) distributions; "
    "coverage is NOT guaranteed under temporal or cross-site domain shift."
)


class LeakageError(ValueError):
    """Raised when evaluation splits violate site, temporal, content, incident, or causality constraints."""

    def __init__(
        self,
        message: str,
        *,
        details: list[str] | None = None,
        checked_samples: int = 0,
        rejected_samples: int = 0,
    ) -> None:
        super().__init__(message)
        self.reason_code = "SPLIT_LEAKAGE_DETECTED"
        self.details = list(details or ())
        self.checked_samples = checked_samples
        self.rejected_samples = rejected_samples


def get_git_sha() -> str:
    """Return short current git commit SHA if available, otherwise 'unknown'."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _config_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _parse_iso(ts: Any) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else None
    except ValueError:
        return None


def _extract_dhash(record: dict[str, Any]) -> int | None:
    raw = record.get("dhash")
    if raw is not None:
        if type(raw) is int:
            return raw
        if isinstance(raw, str) and raw.strip():
            s = raw.strip().lower()
            try:
                return int(s, 16)
            except ValueError as exc:
                raise ValueError(f"Invalid hex dhash value: {raw!r}") from exc
        raise ValueError(f"Invalid dhash type: {type(raw).__name__}")
    img_path = record.get("image_path")
    if img_path:
        p = Path(str(img_path))
        if not p.exists() or not p.is_file():
            raise ValueError(f"Referenced image_path does not exist: {p}")
        try:
            with Image.open(p) as img:
                return compute_dhash(img)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Unreadable image file '{p}': {exc}") from exc
    return None


def _load_manifest_with_meta(
    manifest_path: str | Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation manifest not found: {p}")
    text = p.read_text(encoding="utf-8")
    base_dir = p.parent.resolve()

    def resolve_images(records: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
        for group in records.values():
            for record in group:
                if not isinstance(record, dict):
                    raise ValueError("Each manifest record must be a JSON object")
                if record.get("image_path"):
                    raw_path = Path(str(record["image_path"]))
                    record["image_path"] = str(raw_path if raw_path.is_absolute() else (base_dir / raw_path))
        return records

    if p.suffix.lower() == ".jsonl":
        splits: dict[str, list[dict[str, Any]]] = {sp: [] for sp in ALLOWED_SPLIT_NAMES}
        for line_no, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL line {line_no} must be a JSON object")
            sp_raw = row.get("split")
            if not isinstance(sp_raw, str):
                raise ValueError(f"Invalid split name in JSONL manifest line {line_no}: {sp_raw!r}")
            sp = sp_raw.strip().lower()
            if sp not in splits:
                raise ValueError(f"Invalid split name in JSONL manifest line {line_no}: {sp!r}")
            splits[sp].append(row)
        return resolve_images(splits), {"format": "jsonl", "schema_version": None, "protocol": None}

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Evaluation manifest JSON root must be an object")

    if "splits" in data:
        unknown_top = sorted(set(data.keys()) - ALLOWED_WRAPPER_KEYS)
        if unknown_top:
            raise ValueError(f"Unknown top-level manifest keys: {unknown_top}")
        if not isinstance(data["splits"], dict):
            raise ValueError("Manifest 'splits' field must be an object")
        raw_splits = data["splits"]
        meta = {
            "format": "json",
            "schema_version": data.get("schema_version"),
            "protocol": data.get("protocol"),
        }
    else:
        raw_splits = data
        meta = {"format": "json_flat", "schema_version": None, "protocol": None}

    unknown_splits = sorted(set(raw_splits.keys()) - set(ALLOWED_SPLIT_NAMES))
    if unknown_splits:
        raise ValueError(f"Invalid split name(s) in manifest: {unknown_splits}")

    normalized: dict[str, list[dict[str, Any]]] = {}
    for sp in ALLOWED_SPLIT_NAMES:
        val = raw_splits.get(sp)
        if val is None:
            normalized[sp] = []
        elif isinstance(val, list):
            normalized[sp] = list(val)
        else:
            raise ValueError(f"Split '{sp}' must be a list of records")
    return resolve_images(normalized), meta


def _load_manifest(manifest_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    splits, _ = _load_manifest_with_meta(manifest_path)
    return splits


def validate_no_split_leakage(
    splits: dict[str, list[dict[str, Any]]],
    *,
    near_dup_max_distance: int = 4,
    enforce_temporal: bool = True,
    protocol: str = "protocol_b_new_sites",
) -> dict[str, Any]:
    """Verify strict split integrity across Protocol B (new sites) or Protocol A (known sites future)."""
    if protocol not in ALLOWED_PROTOCOLS:
        raise ValueError(f"Unknown evaluation protocol {protocol!r}; expected one of {sorted(ALLOWED_PROTOCOLS)}")
    if protocol == "protocol_a_known_sites_future" and not enforce_temporal:
        raise ValueError("Protocol A (known sites future) requires enforce_temporal=True")
    if type(near_dup_max_distance) is not int or not 0 <= near_dup_max_distance <= 64:
        raise ValueError("Expected a 64-bit dHash distance in [0,64]")

    split_names = ALLOWED_SPLIT_NAMES
    unknown_keys = sorted(set(splits.keys()) - set(split_names))
    if unknown_keys:
        raise ValueError(f"Unknown split name(s): {unknown_keys}")

    violations: list[str] = []
    offending_ids: set[str] = set()
    seen_ids: set[str] = set()
    checked_samples = 0

    for sp in split_names:
        for i, row in enumerate(splits.get(sp, ())):
            if not isinstance(row, dict):
                raise ValueError(f"{sp}[{i}] record must be a dict")
            checked_samples += 1
            site, sample = row.get("site_id"), row.get("sample_id")
            if not isinstance(site, str) or not site.strip() or site.strip() != site:
                raise ValueError(f"{sp}[{i}] invalid site_id")
            if not isinstance(sample, str) or not sample.strip() or sample in seen_ids:
                raise ValueError(f"{sp}[{i}] invalid or duplicate sample_id")
            seen_ids.add(sample)
            obs_ts = _parse_iso(row.get("timestamp_utc"))
            if enforce_temporal and obs_ts is None:
                raise ValueError(f"{sp}[{i}] requires a timezone-aware timestamp_utc")

            # Baseline temporal causality check (must not approve baseline AFTER observation/incident)
            bl_raw = row.get("baseline_approved_at_utc")
            if bl_raw is not None:
                bl_ts = _parse_iso(bl_raw)
                if bl_ts is None:
                    raise ValueError(f"{sp}[{i}] invalid baseline_approved_at_utc (timezone required)")
                if obs_ts is not None and bl_ts > obs_ts:
                    violations.append(
                        f"BASELINE_CAUSALITY_VIOLATION({sp}:{sample}): baseline {bl_ts.isoformat()} > obs {obs_ts.isoformat()}"
                    )
                    offending_ids.add(sample)
                inc_start_raw = row.get("incident_started_at_utc")
                if inc_start_raw is not None:
                    inc_start_ts = _parse_iso(inc_start_raw)
                    if inc_start_ts is None:
                        raise ValueError(f"{sp}[{i}] invalid incident_started_at_utc (timezone required)")
                    if bl_ts > inc_start_ts:
                        violations.append(
                            f"BASELINE_CAUSALITY_VIOLATION({sp}:{sample}): baseline {bl_ts.isoformat()} > incident_start {inc_start_ts.isoformat()}"
                        )
                        offending_ids.add(sample)

    # 1. Site-disjointness (enforced strictly for Protocol B; tracked for Protocol A)
    sites_by_split: dict[str, set[str]] = {
        sp: {str(r["site_id"]) for r in splits.get(sp, ())}
        for sp in split_names
    }
    site_overlaps_found = False
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = sorted(sites_by_split[s1] & sites_by_split[s2])
            if overlap:
                site_overlaps_found = True
                if protocol == "protocol_b_new_sites":
                    violations.append(f"SITE_OVERLAP({s1},{s2}): {overlap[:10]}")
                    for sp_chk in (s1, s2):
                        for r in splits.get(sp_chk, ()):
                            if r["site_id"] in overlap:
                                offending_ids.add(r["sample_id"])

    # 2. Temporal ordering (train <= val <= cal <= test)
    if enforce_temporal:
        ordered_pairs = [(a, b) for i, a in enumerate(split_names) for b in split_names[i + 1 :]]
        ts_by_split: dict[str, list[tuple[str, datetime]]] = {}
        for sp in split_names:
            ts_by_split[sp] = [
                (r["sample_id"], dt)
                for r in splits.get(sp, ())
                if (dt := _parse_iso(r.get("timestamp_utc"))) is not None
            ]
        for earlier, later in ordered_pairs:
            if ts_by_split[earlier] and ts_by_split[later]:
                max_early_id, max_early = max(ts_by_split[earlier], key=lambda x: x[1])
                min_late_id, min_late = min(ts_by_split[later], key=lambda x: x[1])
                if max_early > min_late:
                    violations.append(
                        f"TEMPORAL_OVERLAP({earlier},{later}): {max_early.isoformat()} > {min_late.isoformat()}"
                    )
                    offending_ids.update((max_early_id, min_late_id))

    # 3. Cross-split exact content hash check (when provided)
    content_by_split: dict[str, dict[str, list[str]]] = {}
    any_content_hash = False
    for sp in split_names:
        mapping: dict[str, list[str]] = {}
        for i, r in enumerate(splits.get(sp, ())):
            ch = r.get("content_sha256")
            if ch is None:
                continue
            if not isinstance(ch, str) or len(ch.strip()) != 64:
                raise ValueError(f"{sp}[{i}] invalid content_sha256")
            any_content_hash = True
            key = ch.strip().lower()
            mapping.setdefault(key, []).append(r["sample_id"])
        content_by_split[sp] = mapping
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            dup_hashes = sorted(set(content_by_split[s1].keys()) & set(content_by_split[s2].keys()))
            for dh_val in dup_hashes[:10]:
                ids1 = content_by_split[s1][dh_val]
                ids2 = content_by_split[s2][dh_val]
                violations.append(f"CONTENT_HASH_OVERLAP({s1},{s2}): {dh_val[:12]}")
                offending_ids.update(ids1)
                offending_ids.update(ids2)

    # 4. Cross-split incident_id isolation (when provided)
    inc_by_split: dict[str, dict[str, list[str]]] = {}
    any_incident_id = False
    for sp in split_names:
        mapping_inc: dict[str, list[str]] = {}
        for i, r in enumerate(splits.get(sp, ())):
            iid = r.get("incident_id")
            if iid is None:
                continue
            if not isinstance(iid, str) or not iid.strip():
                raise ValueError(f"{sp}[{i}] invalid incident_id")
            any_incident_id = True
            mapping_inc.setdefault(iid.strip(), []).append(r["sample_id"])
        inc_by_split[sp] = mapping_inc
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            dup_incs = sorted(set(inc_by_split[s1].keys()) & set(inc_by_split[s2].keys()))
            for inc_val in dup_incs[:10]:
                violations.append(f"INCIDENT_OVERLAP({s1},{s2}): {inc_val}")
                offending_ids.update(inc_by_split[s1][inc_val])
                offending_ids.update(inc_by_split[s2][inc_val])

    # 5. Cross-split perceptual near-duplicate dHash check
    hashes_by_split: dict[str, list[tuple[str, int]]] = {}
    for sp in split_names:
        collected: list[tuple[str, int]] = []
        for idx, r in enumerate(splits.get(sp, ())):
            dh = _extract_dhash(r)
            if dh is None or not 0 <= dh < (1 << 64):
                raise ValueError(f"{sp}[{idx}] requires a valid 64-bit dHash or readable image")
            collected.append((r["sample_id"], dh))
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
                        offending_ids.update((id1, id2))
                        if len(violations) >= 25:
                            break
                if len(violations) >= 25:
                    break

    if violations:
        raise LeakageError(
            f"SPLIT_LEAKAGE_DETECTED: {'; '.join(violations[:5])}",
            details=violations,
            checked_samples=checked_samples,
            rejected_samples=len(offending_ids) or len(violations),
        )

    return {
        "protocol": protocol,
        "checked_samples": checked_samples,
        "rejected_samples": 0,
        "site_disjoint": not site_overlaps_found,
        "temporal_ordered": enforce_temporal,
        "near_duplicate_checked": True,
        "near_dup_max_distance": near_dup_max_distance,
        "content_hash_checked": any_content_hash,
        "incident_disjoint_checked": any_incident_id,
        "baseline_causality_checked": True,
        "split_counts": {sp: len(splits.get(sp, ())) for sp in split_names},
    }


def _confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, int]:
    cm = _confusion_metrics(y_true, y_pred)
    return float(cm["precision"]), float(cm["recall"]), float(cm["f1"]), int(cm["fp"])


def _compute_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Compute exact step-integrated Average Precision (PR-AUC) in pure NumPy."""
    positives = int(np.sum(y_true == 1))
    if positives == 0 or y_true.size == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    recalls = tp / float(positives)
    precisions = tp / np.maximum(tp + fp, 1)
    # Integrate step-wise AP (matches sklearn average_precision_score semantics)
    prev_rec = 0.0
    ap = 0.0
    for rec, prec in zip(recalls, precisions):
        ap += float(prec) * (float(rec) - prev_rec)
        prev_rec = float(rec)
    return round(max(0.0, min(1.0, ap)), 6)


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


def _compute_observation_window_hours(records: list[dict[str, Any]]) -> float | None:
    dts = [dt for r in records if (dt := _parse_iso(r.get("timestamp_utc"))) is not None]
    if len(dts) < 2:
        return None
    span_sec = (max(dts) - min(dts)).total_seconds()
    return round(max(0.0, span_sec / 3600.0), 4)


def _compute_mode_latency_stats(
    records: list[dict[str, Any]],
    mode_name: str,
    *,
    strict: bool,
) -> dict[str, Any]:
    mode_vals: list[float] = []
    for r in records:
        ml_map = r.get("mode_latency_ms")
        if isinstance(ml_map, dict) and ml_map.get(mode_name) is not None:
            mode_vals.append(float(ml_map[mode_name]))
        elif r.get(f"latency_ms_{mode_name}") is not None:
            mode_vals.append(float(r[f"latency_ms_{mode_name}"]))
    if mode_vals:
        arr = np.asarray(mode_vals, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "source": "mode_specific",
        }
    if strict:
        return {"mean_ms": None, "p95_ms": None, "source": "not_measured_per_mode"}
    shared_vals = [
        float(r["detection_latency_ms"])
        for r in records
        if r.get("detection_latency_ms") is not None
    ]
    if not shared_vals:
        return {"mean_ms": None, "p95_ms": None, "source": "unavailable"}
    arr = np.asarray(shared_vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "source": "shared_unmeasured_per_mode",
    }


def _compute_mode_inconclusive_rate(
    records: list[dict[str, Any]],
    mode_name: str,
    *,
    strict: bool,
) -> tuple[float | None, str]:
    mode_flags = [
        bool(r["mode_inconclusive"][mode_name])
        for r in records
        if isinstance(r.get("mode_inconclusive"), dict) and mode_name in r["mode_inconclusive"]
    ]
    if mode_flags:
        return round(sum(1 for f in mode_flags if f) / float(len(records)), 6), "mode_specific"
    if strict and not any("inconclusive" in r for r in records):
        return None, "not_measured_per_mode"
    count = sum(1 for r in records if r.get("inconclusive"))
    return round(count / float(len(records)), 6), "shared_unmeasured_per_mode"


def _compute_incident_metrics(
    test_records: list[dict[str, Any]],
    test_labels: np.ndarray,
    preds: np.ndarray,
    site_days: float,
) -> dict[str, Any]:
    has_inc = any(r.get("incident_id") is not None for r in test_records)
    if not has_inc:
        return {"available": False, "reason": "NO_INCIDENT_ID_IN_MANIFEST"}

    groups: dict[str, list[tuple[dict[str, Any], int, int]]] = {}
    false_open_sites: set[tuple[str, str]] = set()
    for rec, y, yp in zip(test_records, test_labels.tolist(), preds.tolist()):
        iid = rec.get("incident_id")
        if iid:
            groups.setdefault(str(iid), []).append((rec, int(y), int(yp)))
        elif int(y) == 0 and int(yp) == 1:
            dt = _parse_iso(rec.get("timestamp_utc"))
            day = dt.date().isoformat() if dt else "unknown"
            false_open_sites.add((str(rec.get("site_id", "unknown")), day))

    true_incidents = 0
    detected_incidents = 0
    false_alert_opens = len(false_open_sites)
    unique_opens = len(false_open_sites)
    ttfo_secs: list[float] = []

    for items in groups.values():
        items_sorted = sorted(
            items,
            key=lambda t: _parse_iso(t[0].get("timestamp_utc")) or datetime.min.replace(tzinfo=timezone.utc),
        )
        is_true_inc = any(y == 1 for _, y, _ in items_sorted)
        first_open = next((t[0] for t in items_sorted if t[2] == 1), None)
        if is_true_inc:
            true_incidents += 1
            if first_open is not None:
                detected_incidents += 1
                unique_opens += 1
                start_ts = _parse_iso(first_open.get("incident_started_at_utc"))
                if start_ts is None:
                    start_ts = _parse_iso(items_sorted[0][0].get("incident_started_at_utc"))
                open_ts = _parse_iso(first_open.get("timestamp_utc"))
                if start_ts is not None and open_ts is not None:
                    ttfo_secs.append(max(0.0, (open_ts - start_ts).total_seconds()))
        elif first_open is not None:
            unique_opens += 1
            false_alert_opens += 1

    ttfo_stats: dict[str, float | None] = {"mean_sec": None, "p95_sec": None}
    if ttfo_secs:
        arr = np.asarray(ttfo_secs, dtype=np.float64)
        ttfo_stats = {
            "mean_sec": round(float(np.mean(arr)), 3),
            "p95_sec": round(float(np.percentile(arr, 95)), 3),
        }

    return {
        "available": True,
        "true_incidents": true_incidents,
        "detected_incidents": detected_incidents,
        "unique_open_alerts": unique_opens,
        "false_alert_opens": false_alert_opens,
        "incident_recall": round(detected_incidents / true_incidents, 6) if true_incidents > 0 else None,
        "false_alerts_per_site_day": round(false_alert_opens / max(site_days, 1e-9), 6),
        "time_to_first_open_sec": ttfo_stats,
    }


def _site_cluster_bootstrap_ci(
    test_records: list[dict[str, Any]],
    test_labels: np.ndarray,
    preds: np.ndarray,
    *,
    min_sites: int = 10,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    clusters: dict[str, list[int]] = {}
    for idx, rec in enumerate(test_records):
        clusters.setdefault(str(rec["site_id"]), []).append(idx)
    site_keys = sorted(clusters.keys())
    if len(site_keys) < min_sites:
        return {
            "status": "INSUFFICIENT_SITES",
            "site_count": len(site_keys),
            "min_required": min_sites,
        }
    rng = np.random.default_rng(seed)
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    for _ in range(n_boot):
        picked = rng.choice(site_keys, size=len(site_keys), replace=True)
        idxs: list[int] = []
        for s in picked:
            idxs.extend(clusters[str(s)])
        idx_arr = np.asarray(idxs, dtype=np.int64)
        cm = _confusion_metrics(test_labels[idx_arr], preds[idx_arr])
        precs.append(float(cm["precision"]))
        recs.append(float(cm["recall"]))
        f1s.append(float(cm["f1"]))

    def _ci(vals: list[float]) -> list[float]:
        lo, hi = np.percentile(np.asarray(vals, dtype=np.float64), [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "status": "COMPUTED",
        "site_count": len(site_keys),
        "n_boot": n_boot,
        "seed": seed,
        "precision": _ci(precs),
        "recall": _ci(recs),
        "f1": _ci(f1s),
    }


def _evaluate_mode(
    *,
    mode_name: str,
    test_records: list[dict[str, Any]],
    test_labels: np.ndarray,
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_scores: np.ndarray,
    test_probs: np.ndarray | None = None,
    conformal: SplitConformalClassifier | None = None,
    site_days: float,
    obs_window_hours: float | None,
    strict: bool,
    min_sites_for_ci: int = 10,
) -> dict[str, Any]:
    th = _tune_threshold(val_scores, val_labels)
    preds = (test_scores >= th).astype(np.int64)
    cm = _confusion_metrics(test_labels, preds)
    pr_auc = _compute_pr_auc(test_labels, test_scores)
    inc_rate, inc_source = _compute_mode_inconclusive_rate(test_records, mode_name, strict=strict)
    latency = _compute_mode_latency_stats(test_records, mode_name, strict=strict)
    incident_metrics = _compute_incident_metrics(test_records, test_labels, preds, site_days)
    site_count = len({str(r["site_id"]) for r in test_records})
    cluster_ci = _site_cluster_bootstrap_ci(
        test_records,
        test_labels,
        preds,
        min_sites=min_sites_for_ci,
    )

    ece_val: float | None = None
    conf_cov: float | None = None
    conf_abst: float | None = None
    conf_abst_count: int | None = None
    abstention_breakdown: dict[str, Any] | None = None

    if test_probs is not None:
        ece_val = round(compute_ece(test_probs, test_labels), 6)
        if conformal is not None and conformal.qhat is not None:
            covered = 0
            abstained = 0
            decided_idx: list[int] = []
            overall_preds_with_abst: list[int] = []
            for idx, (row, label, raw_pred) in enumerate(
                zip(test_probs, test_labels.tolist(), preds.tolist())
            ):
                pset, is_abst, _ = conformal.classify_with_abstention(row)
                if int(label) in pset:
                    covered += 1
                if is_abst:
                    abstained += 1
                    overall_preds_with_abst.append(0)
                else:
                    decided_idx.append(idx)
                    overall_preds_with_abst.append(int(raw_pred))
            n_tot = float(test_probs.shape[0])
            conf_cov = round(covered / n_tot, 6)
            conf_abst = round(abstained / n_tot, 6)
            conf_abst_count = abstained
            cm_with_abst = _confusion_metrics(
                test_labels,
                np.asarray(overall_preds_with_abst, dtype=np.int64),
            )
            decided_metrics: dict[str, Any] | None = None
            if decided_idx:
                d_arr = np.asarray(decided_idx, dtype=np.int64)
                cm_dec = _confusion_metrics(test_labels[d_arr], preds[d_arr])
                decided_metrics = {
                    "count": len(decided_idx),
                    "tp": cm_dec["tp"],
                    "fp": cm_dec["fp"],
                    "fn": cm_dec["fn"],
                    "tn": cm_dec["tn"],
                    "precision": round(float(cm_dec["precision"]), 6),
                    "recall": round(float(cm_dec["recall"]), 6),
                    "f1": round(float(cm_dec["f1"]), 6),
                    "note": "DECIDED_SUBSET_ONLY_NOT_OVERALL",
                }
            abstention_breakdown = {
                "abstain_count": abstained,
                "abstain_rate": conf_abst,
                "coverage": conf_cov,
                "overall_with_abstention_as_non_alert": {
                    "tp": cm_with_abst["tp"],
                    "fp": cm_with_abst["fp"],
                    "fn": cm_with_abst["fn"],
                    "tn": cm_with_abst["tn"],
                    "precision": round(float(cm_with_abst["precision"]), 6),
                    "recall": round(float(cm_with_abst["recall"]), 6),
                    "f1": round(float(cm_with_abst["f1"]), 6),
                },
                "decided_subset": decided_metrics,
            }

    fp_per_site_day = round(int(cm["fp"]) / max(site_days, 1e-9), 6)
    false_alerts_rate = (
        incident_metrics["false_alerts_per_site_day"]
        if incident_metrics.get("available")
        else fp_per_site_day
    )

    return {
        "validation_threshold": round(th, 6),
        "tp": cm["tp"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tn": cm["tn"],
        "precision": round(float(cm["precision"]), 6),
        "recall": round(float(cm["recall"]), 6),
        "f1": round(float(cm["f1"]), 6),
        "pr_auc": pr_auc,
        "ece": ece_val,
        "conformal_coverage": conf_cov,
        "conformal_abstain_count": conf_abst_count,
        "conformal_abstain_rate": conf_abst,
        "abstention_breakdown": abstention_breakdown,
        "site_count": site_count,
        "site_days": round(site_days, 6),
        "observation_window_hours": obs_window_hours,
        "false_positives_per_site_day": fp_per_site_day,
        "false_alerts_per_site_day": false_alerts_rate,
        "inconclusive_rate": inc_rate,
        "inconclusive_source": inc_source,
        "detection_latency_ms": latency,
        "incident_metrics": incident_metrics,
        "cluster_ci_95": cluster_ci,
        "test_count": len(test_records),
    }


def _extract_ml_logits(records: list[dict[str, Any]]) -> np.ndarray | None:
    if not records or any(r.get("ml_logits") is None for r in records):
        return None
    return np.asarray([r["ml_logits"] for r in records], dtype=np.float64)


def _validate_binary_record_fields(
    splits: dict[str, list[dict[str, Any]]],
    *,
    strict: bool,
) -> bool:
    """Validate binary labels, [0,1] baseline_score, and consistent binary ml_logits columns."""
    any_logits_in_eval = False
    missing_logits_in_eval: list[str] = []

    for sp in ALLOWED_SPLIT_NAMES:
        for i, r in enumerate(splits.get(sp, ())):
            label = r.get("label")
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"{sp}[{i}] expected an integer binary label (0 or 1)")
            value = r.get("baseline_score")
            if sp in {"val", "test"} or value is not None:
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(float(value))
                    or not 0.0 <= float(value) <= 1.0
                ):
                    raise ValueError(f"{sp}[{i}] baseline_score must be finite in [0,1]")
            logits = r.get("ml_logits")
            if logits is not None:
                if (
                    not isinstance(logits, list)
                    or len(logits) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in logits)
                ):
                    raise ValueError(f"{sp}[{i}] expected finite binary logits [clean, defaced]")
                if sp in {"val", "cal", "test"}:
                    any_logits_in_eval = True
            elif sp in {"val", "cal", "test"} and splits.get(sp):
                missing_logits_in_eval.append(f"{sp}[{i}]")

    if any_logits_in_eval and missing_logits_in_eval:
        raise ValueError(
            f"Inconsistent ml_logits column: present on some rows but missing at {missing_logits_in_eval[:5]}"
        )
    if strict and any_logits_in_eval and not splits.get("cal"):
        raise ValueError("Strict benchmark mode requires a non-empty independent 'cal' split for ML evaluation")
    return any_logits_in_eval


def evaluate_dataset(
    manifest_path: str | Path,
    *,
    alpha: float = 0.05,
    near_dup_max_distance: int = 4,
    enforce_temporal: bool = True,
    hybrid_ml_weight: float = 0.5,
    strict: bool = False,
    protocol: str | None = None,
    min_sites_for_ci: int = 10,
) -> dict[str, Any]:
    """Validate splits for leakage, tune thresholds strictly on val, calibrate on cal, evaluate on test."""
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not math.isfinite(hybrid_ml_weight) or not 0.0 <= hybrid_ml_weight <= 1.0:
        raise ValueError("Expected hybrid_ml_weight in [0,1]")

    splits, manifest_meta = _load_manifest_with_meta(manifest_path)
    effective_protocol = protocol or manifest_meta.get("protocol") or "protocol_b_new_sites"

    leakage_report = validate_no_split_leakage(
        splits,
        near_dup_max_distance=near_dup_max_distance,
        enforce_temporal=enforce_temporal,
        protocol=effective_protocol,
    )

    val_recs = splits["val"]
    test_recs = splits["test"]
    if strict and not splits["train"]:
        raise ValueError("Strict benchmark mode requires a non-empty 'train' split")
    if not val_recs or not test_recs:
        raise ValueError("Evaluation manifest must contain non-empty 'val' and 'test' splits")

    has_ml_logits = _validate_binary_record_fields(splits, strict=strict)

    val_labels = np.asarray([int(r["label"]) for r in val_recs], dtype=np.int64)
    test_labels = np.asarray([int(r["label"]) for r in test_recs], dtype=np.int64)
    val_base = np.asarray([float(r["baseline_score"]) for r in val_recs], dtype=np.float64)
    test_base = np.asarray([float(r["baseline_score"]) for r in test_recs], dtype=np.float64)

    site_days = _compute_site_days(test_recs)
    obs_window_hours = _compute_observation_window_hours(test_recs)

    modes: dict[str, Any] = {}
    modes["baseline_only"] = _evaluate_mode(
        mode_name="baseline_only",
        test_records=test_recs,
        test_labels=test_labels,
        val_scores=val_base,
        val_labels=val_labels,
        test_scores=test_base,
        site_days=site_days,
        obs_window_hours=obs_window_hours,
        strict=strict,
        min_sites_for_ci=min_sites_for_ci,
    )
    modes["baseline_only"]["calibration_status"] = "NOT_CALIBRATED"

    calibration_meta: dict[str, Any] = {"enabled": False, "coverage_guarantee_claimed": False}
    if has_ml_logits:
        val_logits = _extract_ml_logits(val_recs)
        test_logits = _extract_ml_logits(test_recs)
        assert val_logits is not None and test_logits is not None

        raw_val_probs = apply_temperature_scaling(val_logits, 1.0)
        raw_test_probs = apply_temperature_scaling(test_logits, 1.0)
        raw_ece = compute_ece(raw_test_probs, test_labels)

        # Freeze temperature strictly on validation split.
        temp = fit_temperature(val_logits, val_labels)
        cal_val_probs = apply_temperature_scaling(val_logits, temp)
        cal_test_probs = apply_temperature_scaling(test_logits, temp)

        # Fit conformal qhat strictly on independent 'cal' split when provided.
        conformal = SplitConformalClassifier(alpha=alpha)
        cal_recs = splits["cal"]
        if cal_recs:
            cal_logits = _extract_ml_logits(cal_recs)
            if cal_logits is None:
                raise ValueError("Missing logits in conformal calibration split")
            cal_probs = apply_temperature_scaling(cal_logits, temp)
            cal_labels = np.asarray([int(r["label"]) for r in cal_recs], dtype=np.int64)
            qhat = conformal.fit(cal_probs, cal_labels)
            conformal_source = "cal"
            descriptive_only = False
        else:
            qhat = conformal.fit(cal_val_probs, val_labels)
            conformal_source = "val_reused_descriptive_only"
            descriptive_only = True

        val_ml_score = cal_val_probs[:, 1]
        test_ml_score = cal_test_probs[:, 1]

        modes["ml_only"] = _evaluate_mode(
            mode_name="ml_only",
            test_records=test_recs,
            test_labels=test_labels,
            val_scores=val_ml_score,
            val_labels=val_labels,
            test_scores=test_ml_score,
            test_probs=cal_test_probs,
            conformal=conformal,
            site_days=site_days,
            obs_window_hours=obs_window_hours,
            strict=strict,
            min_sites_for_ci=min_sites_for_ci,
        )
        modes["ml_only"]["calibration_status"] = (
            "CALIBRATED_SPLIT_CONFORMAL" if not descriptive_only else "DESCRIPTIVE_ONLY_VAL_REUSED"
        )

        w_ml = float(hybrid_ml_weight)
        val_hybrid = (1.0 - w_ml) * val_base + w_ml * val_ml_score
        test_hybrid = (1.0 - w_ml) * test_base + w_ml * test_ml_score
        modes["hybrid"] = _evaluate_mode(
            mode_name="hybrid",
            test_records=test_recs,
            test_labels=test_labels,
            val_scores=val_hybrid,
            val_labels=val_labels,
            test_scores=test_hybrid,
            # A fused ranking score is not a calibrated probability.
            test_probs=None,
            conformal=None,
            site_days=site_days,
            obs_window_hours=obs_window_hours,
            strict=strict,
            min_sites_for_ci=min_sites_for_ci,
        )
        modes["hybrid"]["calibration_status"] = "NOT_CALIBRATED"
        modes["hybrid"]["ml_weight"] = w_ml

        calibration_meta = {
            "enabled": True,
            "conformal_source": conformal_source,
            "conformal_count": len(cal_recs or val_recs),
            "descriptive_only": descriptive_only,
            "coverage_guarantee_claimed": False,
            "exchangeability_note": EXCHANGEABILITY_NOTE,
            "temperature": round(temp, 6),
            "uncalibrated_test_ece": round(raw_ece, 6),
            "calibrated_test_ece": modes["ml_only"]["ece"],
            "conformal_alpha": alpha,
            "conformal_qhat": round(qhat, 6),
            "val_uncalibrated_ece": round(compute_ece(raw_val_probs, val_labels), 6),
        }

    protocol_spec = (
        {
            "id": "protocol_a_known_sites_future",
            "description": "Future observations on known sites using previously approved past baselines.",
        }
        if effective_protocol == "protocol_a_known_sites_future"
        else {
            "id": "protocol_b_new_sites",
            "description": "Completely unseen sites with independent clean baselines approved before incidents.",
        }
    )

    return {
        "schema_version": EVAL_SCHEMA_VERSION,
        "note": "EVALUATION_REPORT",
        "score_source": "manifest_precomputed",
        "benchmark_mode": "strict" if strict else "legacy_compatible",
        "real_world_accuracy_status": "REAL_WORLD_ACCURACY_UNVERIFIED",
        "protocol_spec": protocol_spec,
        "provenance": {
            "scoring_function_version": f"eval_harness:{EVAL_SCHEMA_VERSION}/rules:{RULES_VERSION}",
            "config_hash": _config_hash(
                {
                    "alpha": alpha,
                    "near_dup_max_distance": near_dup_max_distance,
                    "enforce_temporal": enforce_temporal,
                    "hybrid_ml_weight": hybrid_ml_weight,
                    "strict": strict,
                    "protocol": effective_protocol,
                    "min_sites_for_ci": min_sites_for_ci,
                }
            ),
            "git_sha": get_git_sha(),
            "manifest_format": manifest_meta.get("format"),
            "manifest_schema_version": manifest_meta.get("schema_version"),
        },
        "leakage_checks": leakage_report,
        "calibration": calibration_meta,
        "modes": modes,
    }
