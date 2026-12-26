"""Offline replay and feature-group ablation harness running real compare_snapshots + evaluate_diff.

Zero network access: operates strictly on authorized local PNG + HTML/snapshot bundles.
Never injects arbitrary weights into decision.py; documents clearly which signals gate
decisions versus which signals are currently recorded as telemetry only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import RULES_VERSION
from .compare import (
    DiffMetrics,
    PageSnapshot,
    compare_snapshots,
    extract_dom_signature,
)
from .config import ThresholdsConfig
from .decision import evaluate_diff
from .detectors.base import DetectorRegistry
from .detectors.dom_pqgram import extract_dom_pqgrams
from .detectors.supply_chain import extract_security_headers, extract_supply_chain_artifacts
from .engine import snapshot_from_dict
from .eval_harness import _compute_pr_auc, _confusion_metrics, get_git_sha

REPLAY_SCHEMA_VERSION = "1.0.0"

FEATURE_USAGE_AUDIT: dict[str, list[str]] = {
    "active_in_decision_engine": [
        "viewport_ssim",
        "below_fold_ssim",
        "phash_distance",
        "changed_pixel_ratio",
        "title_changed",
        "text_similarity",
        "main_text_similarity",
        "dom_similarity",
        "added_iframes",
        "added_external_links",
        "added_scripts",
        "important_links_changed",
        "defacement_keyword_hits_added",
        "added_inline_script_hashes",
        "added_form_actions",
        "sri_removed_scripts",
        "degraded_security_headers",
        "plugin_findings",
    ],
    "telemetry_only_not_gating_decision": [
        "ms_ssim",
        "color_jsd",
        "dom_pqgram_similarity",
        "text_simhash_similarity",
        "text_shingle_jaccard",
    ],
}


def _snapshot_from_entry(entry: dict[str, Any], base_dir: Path) -> PageSnapshot:
    if isinstance(entry.get("snapshot"), dict):
        return snapshot_from_dict(entry["snapshot"])
    html_raw = entry.get("html")
    if html_raw is None and entry.get("html_path"):
        hp = Path(str(entry["html_path"]))
        resolved = hp if hp.is_absolute() else (base_dir / hp)
        html_raw = resolved.read_text(encoding="utf-8")
    html_text = str(html_raw or "")
    sc = extract_supply_chain_artifacts(html_text)
    hdrs = extract_security_headers(entry.get("headers") if isinstance(entry.get("headers"), dict) else None)
    return PageSnapshot(
        title=str(entry.get("title", "")),
        visible_text=str(entry.get("visible_text", "")),
        main_text=str(entry.get("main_text", entry.get("visible_text", ""))),
        dom_signature=extract_dom_signature(html_text),
        links=tuple(str(u) for u in (entry.get("links") or ())),
        external_links=tuple(str(u) for u in (entry.get("external_links") or ())),
        script_srcs=tuple(str(u) for u in (entry.get("script_srcs") or ())),
        iframe_srcs=tuple(str(u) for u in (entry.get("iframe_srcs") or ())),
        full_page_height=int(entry.get("full_page_height", 720)),
        viewport_height=int(entry.get("viewport_height", 720)),
        dom_pqgrams=extract_dom_pqgrams(html_text),
        inline_script_hashes=sc.inline_script_hashes,
        form_actions=sc.form_actions,
        script_sri=sc.script_sri,
        security_headers=hdrs,
    )


def _resolve_optional_path(raw: Any, base_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw))
    return p if p.is_absolute() else (base_dir / p)


def _evaluate_binary_signal(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    preds = (scores >= threshold).astype(np.int64)
    cm = _confusion_metrics(labels, preds)
    return {
        "threshold": threshold,
        "tp": cm["tp"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tn": cm["tn"],
        "precision": round(float(cm["precision"]), 6),
        "recall": round(float(cm["recall"]), 6),
        "f1": round(float(cm["f1"]), 6),
        "pr_auc": _compute_pr_auc(labels, scores),
    }


def _extract_anomaly_signals(metrics: DiffMetrics, th: ThresholdsConfig) -> dict[str, float]:
    """Map individual DiffMetrics components into [0, 1] anomaly indicators for ablation only."""
    visual_major = float(
        metrics.viewport_ssim <= th.ssim_major_change_max
        or metrics.phash_distance >= th.phash_major_change_min
        or metrics.changed_pixel_ratio >= th.changed_pixel_major_min
    )
    text_dom_major = float(
        metrics.text_similarity <= th.text_similarity_major_max
        or metrics.main_text_similarity <= th.text_similarity_major_max
        or metrics.dom_similarity <= th.dom_similarity_major_max
    )
    sc_hit = float(
        bool(
            metrics.added_iframes
            or metrics.added_external_links
            or metrics.added_scripts
            or metrics.important_links_changed
            or metrics.added_inline_script_hashes
            or metrics.added_form_actions
            or metrics.sri_removed_scripts
            or metrics.degraded_security_headers
        )
    )
    core_all = float(max(0.0, min(1.0, 1.0 - min(metrics.viewport_ssim, metrics.text_similarity, metrics.dom_similarity))))
    return {
        "core_visual_only": visual_major,
        "core_text_dom_only": text_dom_major,
        "core_all": core_all,
        "core_plus_supply_chain": float(max(core_all, sc_hit)),
        "ms_ssim_anomaly": round(1.0 - float(metrics.ms_ssim if metrics.ms_ssim is not None else 1.0), 6),
        "color_jsd": round(float(metrics.color_jsd if metrics.color_jsd is not None else 0.0), 6),
        "dom_pqgram_distance": round(
            1.0 - float(metrics.dom_pqgram_similarity if metrics.dom_pqgram_similarity is not None else 1.0), 6
        ),
        "text_simhash_distance": round(
            1.0 - float(metrics.text_simhash_similarity if metrics.text_simhash_similarity is not None else 1.0), 6
        ),
        "text_shingle_distance": round(
            1.0 - float(metrics.text_shingle_jaccard if metrics.text_shingle_jaccard is not None else 1.0), 6
        ),
    }


def run_signal_ablation(
    replay_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare individual feature groups on the exact same replay set (no production weights changed)."""
    labeled = [r for r in replay_records if type(r.get("label")) is int and r["label"] in (0, 1)]
    if not labeled:
        return {"available": False, "reason": "NO_BINARY_LABELS_IN_REPLAY_BUNDLE"}

    labels = np.asarray([int(r["label"]) for r in labeled], dtype=np.int64)
    group_names = (
        "core_visual_only",
        "core_text_dom_only",
        "core_all",
        "core_plus_supply_chain",
        "ms_ssim_anomaly",
        "color_jsd",
        "dom_pqgram_distance",
        "text_simhash_distance",
        "text_shingle_distance",
    )
    results: dict[str, Any] = {}
    for name in group_names:
        scores = np.asarray([float(r["ablation_signals"][name]) for r in labeled], dtype=np.float64)
        th_val = 0.5 if name in {"core_visual_only", "core_text_dom_only"} else 0.25
        results[name] = _evaluate_binary_signal(labels, scores, threshold=th_val)

    # Also report exact production decision_engine output (SUSPECTED_DEFACEMENT or REVIEW as alert)
    prod_review_or_more = np.asarray(
        [1 if r["content_verdict"] in {"SUSPECTED_DEFACEMENT", "REVIEW"} else 0 for r in labeled],
        dtype=np.int64,
    )
    prod_takeover = np.asarray(
        [1 if r["content_verdict"] == "SUSPECTED_DEFACEMENT" else 0 for r in labeled],
        dtype=np.int64,
    )
    cm_rev = _confusion_metrics(labels, prod_review_or_more)
    cm_tak = _confusion_metrics(labels, prod_takeover)
    return {
        "available": True,
        "sample_count": len(labeled),
        "note": "ABLATION_DESCRIPTIVE_ONLY_NO_WEIGHTS_ADDED_TO_DECISION_ENGINE",
        "groups": results,
        "production_decision_verdicts": {
            "review_or_suspected_defacement": {
                k: round(float(v), 6) if isinstance(v, float) else v for k, v in cm_rev.items()
            },
            "suspected_defacement_only": {
                k: round(float(v), 6) if isinstance(v, float) else v for k, v in cm_tak.items()
            },
        },
    }


def _plugin_metadata(detector_registry: DetectorRegistry | None) -> list[dict[str, Any]]:
    if detector_registry is None:
        return []
    out: list[dict[str, Any]] = []
    for name in detector_registry.list_detectors():
        det = detector_registry.get(name)
        ver = getattr(det, "version", "unspecified")
        cfg = getattr(det, "config", None)
        out.append(
            {
                "name": name,
                "version": str(ver),
                "config": cfg if isinstance(cfg, (dict, list, str, int, float, bool)) else None,
            }
        )
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ablate_metrics(metrics: DiffMetrics, drop_group: str) -> DiffMetrics:
    """Return a copy of DiffMetrics neutralizing one active signal group for leave-one-group-out ablation."""
    if drop_group == "visual":
        return dataclasses.replace(
            metrics,
            viewport_ssim=1.0,
            below_fold_ssim=None,
            phash_distance=0,
            changed_pixel_ratio=0.0,
            below_fold_changed_pixel_ratio=None,
            below_fold_change_detected=False,
        )
    if drop_group == "text":
        return dataclasses.replace(
            metrics,
            title_changed=False,
            text_similarity=1.0,
            main_text_similarity=1.0,
            defacement_keyword_hits_added=(),
        )
    if drop_group == "dom":
        return dataclasses.replace(metrics, dom_similarity=1.0)
    if drop_group == "supply_chain":
        return dataclasses.replace(
            metrics,
            added_iframes=(),
            added_external_links=(),
            added_scripts=(),
            important_links_changed=(),
            added_inline_script_hashes=(),
            added_form_actions=(),
            sri_removed_scripts=(),
            degraded_security_headers=(),
        )
    return metrics


def run_pipeline_leave_one_group_out(
    metrics_items: list[tuple[dict[str, Any], DiffMetrics, ThresholdsConfig]],
) -> dict[str, Any]:
    """Re-run evaluate_diff() dropping one active signal group at a time on the same replay set."""
    labeled = [item for item in metrics_items if type(item[0].get("label")) is int and item[0]["label"] in (0, 1)]
    if not labeled:
        return {"available": False, "reason": "NO_BINARY_LABELS_IN_REPLAY_BUNDLE"}

    labels = np.asarray([int(rec["label"]) for rec, _, _ in labeled], dtype=np.int64)
    variants = (
        ("full_pipeline", None),
        ("without_visual", "visual"),
        ("without_text", "text"),
        ("without_dom", "dom"),
        ("without_supply_chain", "supply_chain"),
    )
    out: dict[str, Any] = {}
    for var_name, drop in variants:
        preds_rev: list[int] = []
        preds_takeover: list[int] = []
        for rec, m, th in labeled:
            ablated = m if drop is None else _ablate_metrics(m, drop)
            dec = evaluate_diff(
                metrics=ablated,
                thresholds=th,
                baseline_id=str(rec.get("sample_id", "ablation")),
                ml_status="DISABLED",
                is_recapture_confirmation=bool(rec.get("is_recapture_confirmation", False)),
            )
            preds_rev.append(1 if dec.content_verdict in {"SUSPECTED_DEFACEMENT", "REVIEW"} else 0)
            preds_takeover.append(1 if dec.content_verdict == "SUSPECTED_DEFACEMENT" else 0)
        cm_rev = _confusion_metrics(labels, np.asarray(preds_rev, dtype=np.int64))
        cm_tak = _confusion_metrics(labels, np.asarray(preds_takeover, dtype=np.int64))
        out[var_name] = {
            "dropped_group": drop,
            "review_or_suspected_defacement": {
                k: round(float(v), 6) if isinstance(v, float) else v for k, v in cm_rev.items()
            },
            "suspected_defacement_only": {
                k: round(float(v), 6) if isinstance(v, float) else v for k, v in cm_tak.items()
            },
        }
    return {
        "available": True,
        "sample_count": len(labeled),
        "note": "PIPELINE_LEAVE_ONE_GROUP_OUT_DESCRIPTIVE_ONLY",
        "variants": out,
    }


def replay_bundle(
    manifest_path: str | Path,
    *,
    detector_registry: DetectorRegistry | None = None,
    thresholds: ThresholdsConfig | None = None,
    include_ablation: bool = True,
) -> dict[str, Any]:
    """Run real compare_snapshots() + evaluate_diff() offline over a local replay bundle."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Replay bundle manifest not found: {p}")
    base_dir = p.parent.resolve()
    manifest_sha256 = _sha256_file(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("samples"), list):
        raise ValueError("Replay bundle manifest must be a JSON object containing a 'samples' list")

    th = thresholds or ThresholdsConfig()
    plugins_meta = _plugin_metadata(detector_registry)
    cfg_digest = hashlib.sha256(
        json.dumps(
            {
                "thresholds": asdict(th),
                "detectors": plugins_meta,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]

    records: list[dict[str, Any]] = []
    metrics_items: list[tuple[dict[str, Any], DiffMetrics, ThresholdsConfig]] = []
    artifact_hashes: dict[str, str] = {}
    seen_sample_ids: set[str] = set()
    parity_mismatches = 0
    parity_checked = 0
    reason_code_checked = 0
    reason_code_mismatches = 0
    full_parity_checked = 0
    full_parity_mismatches = 0

    for idx, sample in enumerate(data["samples"]):
        if not isinstance(sample, dict):
            raise ValueError(f"samples[{idx}] must be an object")
        sample_id = str(sample.get("sample_id", f"replay_{idx}"))
        if sample_id in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id in replay bundle: {sample_id!r}")
        seen_sample_ids.add(sample_id)
        base_entry = sample.get("baseline") or {}
        curr_entry = sample.get("current") or {}

        base_vp = _resolve_optional_path(base_entry.get("viewport_path"), base_dir)
        curr_vp = _resolve_optional_path(curr_entry.get("viewport_path"), base_dir)
        if base_vp is None or curr_vp is None or not base_vp.exists() or not curr_vp.exists():
            raise ValueError(f"samples[{idx}] missing readable baseline/current viewport_path")

        base_full = _resolve_optional_path(base_entry.get("full_page_path"), base_dir)
        curr_full = _resolve_optional_path(curr_entry.get("full_page_path"), base_dir)
        for role_label, fpath in (
            ("baseline_viewport", base_vp),
            ("current_viewport", curr_vp),
            ("baseline_full", base_full),
            ("current_full", curr_full),
        ):
            if fpath is not None and fpath.exists():
                artifact_hashes[f"{sample_id}:{role_label}"] = _sha256_file(fpath)

        base_snap = _snapshot_from_entry(base_entry, base_dir)
        curr_snap = _snapshot_from_entry(curr_entry, base_dir)

        t0 = time.monotonic()
        metrics = compare_snapshots(
            baseline_viewport_path=base_vp,
            current_viewport_path=curr_vp,
            baseline_full_path=base_full,
            current_full_path=curr_full,
            baseline_snapshot=base_snap,
            current_snapshot=curr_snap,
            ssim_below_fold_review_max=th.ssim_below_fold_review_max,
            detector_registry=detector_registry,
        )
        is_recap = bool(sample.get("is_recapture_confirmation", False))
        decision = evaluate_diff(
            metrics=metrics,
            thresholds=th,
            baseline_id=str(sample.get("baseline_id", f"bl_replay_{idx}")),
            ml_status="DISABLED",
            is_recapture_confirmation=is_recap,
        )
        dur_ms = round((time.monotonic() - t0) * 1000.0, 3)

        expected_verdict = sample.get("runtime_verdict")
        parity_match: bool | None = None
        if expected_verdict is not None:
            parity_checked += 1
            parity_match = decision.content_verdict == str(expected_verdict)
            if not parity_match:
                parity_mismatches += 1

        expected_reasons = sample.get("runtime_reason_codes")
        reason_match: bool | None = None
        if isinstance(expected_reasons, list):
            reason_code_checked += 1
            reason_match = sorted(set(decision.reason_codes)) == sorted(set(str(x) for x in expected_reasons))
            if not reason_match:
                reason_code_mismatches += 1
        elif expected_reasons is not None:
            raise ValueError(f"samples[{idx}].runtime_reason_codes must be a list of strings")

        if parity_match is not None and reason_match is not None:
            full_parity_checked += 1
            if not (parity_match and reason_match):
                full_parity_mismatches += 1

        rec_out = {
            "sample_id": sample_id,
            "label": sample.get("label"),
            "is_recapture_confirmation": is_recap,
            "content_verdict": decision.content_verdict,
            "reason_codes": list(decision.reason_codes),
            "scores": metrics.to_scores_dict(),
            "replay_latency_ms": dur_ms,
            "runtime_parity_match": parity_match,
            "runtime_reason_codes_match": reason_match,
            "ablation_signals": _extract_anomaly_signals(metrics, th),
        }
        records.append(rec_out)
        metrics_items.append((rec_out, metrics, th))

    if include_ablation:
        ablation = run_signal_ablation(records)
        if ablation.get("available"):
            ablation["single_signal_descriptive"] = ablation["groups"]
            ablation["pipeline_leave_one_group_out"] = run_pipeline_leave_one_group_out(metrics_items)
    else:
        ablation = {"available": False, "reason": "DISABLED"}

    return {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "note": "RUNTIME_REPLAY_REPORT",
        "score_source": "runtime_replay",
        "real_world_accuracy_status": "REAL_WORLD_ACCURACY_UNVERIFIED",
        "provenance": {
            "scoring_function_version": f"replay:{REPLAY_SCHEMA_VERSION}/rules:{RULES_VERSION}",
            "config_hash": cfg_digest,
            "manifest_sha256": manifest_sha256,
            "artifact_hashes": artifact_hashes,
            "plugins": plugins_meta,
            "git_sha": get_git_sha(),
        },
        "feature_usage_audit": FEATURE_USAGE_AUDIT,
        "runtime_parity": {
            "checked": parity_checked,
            "mismatches": parity_mismatches,
            "unchecked": len(records) - parity_checked,
            "all_matched": (
                False if parity_mismatches else True if 0 < parity_checked == len(records) else None
            ),
            "verdict_all_matched": (
                False if parity_mismatches else True if 0 < parity_checked == len(records) else None
            ),
            "reason_code_checked": reason_code_checked,
            "reason_code_mismatches": reason_code_mismatches,
            "reason_code_unchecked": len(records) - reason_code_checked,
            "reason_code_all_matched": (
                False
                if reason_code_mismatches
                else True
                if 0 < reason_code_checked == len(records)
                else None
            ),
            "full_verdict_and_reasons_all_matched": (
                False
                if full_parity_mismatches
                else True
                if 0 < full_parity_checked == len(records)
                else None
            ),
        },
        "sample_count": len(records),
        "ablation": ablation,
        "samples": records,
    }
