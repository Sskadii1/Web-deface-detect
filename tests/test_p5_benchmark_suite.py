"""Comprehensive P5 benchmark, schema, Protocol A/B, replay, ablation, and incident metrics tests."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from web_deface_detect.eval_harness import LeakageError, evaluate_dataset, validate_no_split_leakage
from web_deface_detect.replay import FEATURE_USAGE_AUDIT, replay_bundle


def _base_four_splits() -> dict[str, list[dict[str, object]]]:
    return {
        "train": [
            {
                "sample_id": "tr-0",
                "site_id": "site-train",
                "timestamp_utc": "2026-01-01T00:00:00Z",
                "baseline_approved_at_utc": "2025-12-31T00:00:00Z",
                "dhash": "0000000000000000",
                "content_sha256": "a" * 64,
                "label": 0,
                "baseline_score": 0.05,
                "ml_logits": [3.0, -3.0],
            },
            {
                "sample_id": "tr-1",
                "site_id": "site-train",
                "timestamp_utc": "2026-01-01T01:00:00Z",
                "baseline_approved_at_utc": "2025-12-31T00:00:00Z",
                "incident_id": "inc-tr-1",
                "incident_started_at_utc": "2026-01-01T00:50:00Z",
                "dhash": "ffff000000000000",
                "content_sha256": "b" * 64,
                "label": 1,
                "baseline_score": 0.95,
                "ml_logits": [-3.0, 3.0],
            },
        ],
        "val": [
            {
                "sample_id": "val-0",
                "site_id": "site-val",
                "timestamp_utc": "2026-01-02T00:00:00Z",
                "baseline_approved_at_utc": "2026-01-01T12:00:00Z",
                "dhash": "0000ffff00000000",
                "content_sha256": "c" * 64,
                "label": 0,
                "baseline_score": 0.1,
                "ml_logits": [2.8, -2.8],
            },
            {
                "sample_id": "val-1",
                "site_id": "site-val",
                "timestamp_utc": "2026-01-02T01:00:00Z",
                "baseline_approved_at_utc": "2026-01-01T12:00:00Z",
                "incident_id": "inc-val-1",
                "incident_started_at_utc": "2026-01-02T00:50:00Z",
                "dhash": "00000000ffff0000",
                "content_sha256": "d" * 64,
                "label": 1,
                "baseline_score": 0.9,
                "ml_logits": [-2.8, 2.8],
            },
        ],
        "cal": [
            {
                "sample_id": "cal-0",
                "site_id": "site-cal",
                "timestamp_utc": "2026-01-03T00:00:00Z",
                "baseline_approved_at_utc": "2026-01-02T12:00:00Z",
                "dhash": "f0f0f0f000000000",
                "content_sha256": "e" * 64,
                "label": 0,
                "baseline_score": 0.12,
                "ml_logits": [3.2, -3.2],
            },
            {
                "sample_id": "cal-1",
                "site_id": "site-cal",
                "timestamp_utc": "2026-01-03T01:00:00Z",
                "baseline_approved_at_utc": "2026-01-02T12:00:00Z",
                "incident_id": "inc-cal-1",
                "incident_started_at_utc": "2026-01-03T00:40:00Z",
                "dhash": "0f0f0f0f00000000",
                "content_sha256": "f" * 64,
                "label": 1,
                "baseline_score": 0.88,
                "ml_logits": [-3.2, 3.2],
            },
        ],
        "test": [
            {
                "sample_id": "te-0",
                "site_id": "site-test",
                "timestamp_utc": "2026-01-04T00:00:00Z",
                "baseline_approved_at_utc": "2026-01-03T12:00:00Z",
                "dhash": "aaaa555500000000",
                "content_sha256": "1" * 64,
                "label": 0,
                "baseline_score": 0.08,
                "ml_logits": [3.1, -3.1],
                "mode_latency_ms": {"baseline_only": 100.0, "ml_only": 400.0, "hybrid": 450.0},
                "mode_inconclusive": {"baseline_only": False, "ml_only": False, "hybrid": False},
            },
            {
                "sample_id": "te-1",
                "site_id": "site-test",
                "timestamp_utc": "2026-01-04T01:05:00Z",
                "baseline_approved_at_utc": "2026-01-03T12:00:00Z",
                "incident_id": "inc-test-1",
                "incident_started_at_utc": "2026-01-04T01:00:00Z",
                "dhash": "5555aaaa00000000",
                "content_sha256": "2" * 64,
                "label": 1,
                "baseline_score": 0.94,
                "ml_logits": [-3.1, 3.1],
                "mode_latency_ms": {"baseline_only": 120.0, "ml_only": 420.0, "hybrid": 470.0},
                "mode_inconclusive": {"baseline_only": False, "ml_only": True, "hybrid": True},
            },
            {
                "sample_id": "te-2",
                "site_id": "site-test",
                "timestamp_utc": "2026-01-04T01:10:00Z",
                "baseline_approved_at_utc": "2026-01-03T12:00:00Z",
                "incident_id": "inc-test-1",
                "incident_started_at_utc": "2026-01-04T01:00:00Z",
                "dhash": "5555aaaa000000ff",
                "content_sha256": "3" * 64,
                "label": 1,
                "baseline_score": 0.96,
                "ml_logits": [-3.3, 3.3],
                "mode_latency_ms": {"baseline_only": 110.0, "ml_only": 430.0, "hybrid": 480.0},
                "mode_inconclusive": {"baseline_only": False, "ml_only": False, "hybrid": False},
            },
        ],
    }


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (96, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def test_strict_mode_requires_cal_and_reports_full_metrics(tmp_path: Path) -> None:
    manifest = _base_four_splits()
    p_ok = _write_json(tmp_path / "strict_ok.json", {"schema_version": "2.0.0", "splits": manifest})
    report = evaluate_dataset(p_ok, strict=True)

    assert report["schema_version"] == "2.0.0"
    assert report["benchmark_mode"] == "strict"
    assert report["score_source"] == "manifest_precomputed"
    assert report["real_world_accuracy_status"] == "REAL_WORLD_ACCURACY_UNVERIFIED"
    assert report["calibration"]["conformal_source"] == "cal"
    assert report["calibration"]["descriptive_only"] is False
    assert report["calibration"]["coverage_guarantee_claimed"] is False

    m_base = report["modes"]["baseline_only"]
    m_ml = report["modes"]["ml_only"]
    m_hyb = report["modes"]["hybrid"]
    assert m_base["tp"] == 2 and m_base["tn"] == 1 and m_base["fp"] == 0 and m_base["fn"] == 0
    assert m_base["pr_auc"] == 1.0
    # Per-mode latency differs across modes (never overwritten by one shared value)
    assert m_base["detection_latency_ms"]["mean_ms"] == 110.0
    assert m_ml["detection_latency_ms"]["mean_ms"] == pytest.approx(416.667, abs=0.01)
    assert m_hyb["detection_latency_ms"]["source"] == "mode_specific"
    assert m_base["inconclusive_rate"] == 0.0
    assert m_ml["inconclusive_rate"] == pytest.approx(1.0 / 3.0, abs=1e-5)

    # Incident metrics collapse te-1 and te-2 into 1 unique OPEN alert, TTFO = 300s
    inc = m_base["incident_metrics"]
    assert inc["available"] is True
    assert inc["true_incidents"] == 1
    assert inc["detected_incidents"] == 1
    assert inc["unique_open_alerts"] == 1
    assert inc["false_alert_opens"] == 0
    assert inc["time_to_first_open_sec"]["mean_sec"] == 300.0

    # Hybrid remains NOT_CALIBRATED with null ECE and conformal metrics
    assert m_hyb["calibration_status"] == "NOT_CALIBRATED"
    assert m_hyb["ece"] is None
    assert m_hyb["conformal_coverage"] is None
    assert m_hyb["conformal_abstain_rate"] is None

    # Abstention breakdown present on ml_only
    assert m_ml["abstention_breakdown"] is not None
    assert "overall_with_abstention_as_non_alert" in m_ml["abstention_breakdown"]

    # < 10 sites -> INSUFFICIENT_SITES for cluster bootstrap CI
    assert m_base["cluster_ci_95"]["status"] == "INSUFFICIENT_SITES"

    # Removing cal split must fail in strict mode
    no_cal = deepcopy(manifest)
    no_cal.pop("cal")
    p_no_cal = _write_json(tmp_path / "no_cal.json", {"splits": no_cal})
    with pytest.raises(ValueError, match="cal"):
        evaluate_dataset(p_no_cal, strict=True)

    # Strict mode also marks shared-only latency as not_measured_per_mode
    shared_lat = deepcopy(manifest)
    for row in shared_lat["test"]:
        row.pop("mode_latency_ms")
        row["detection_latency_ms"] = 999.0
    rep_shared = evaluate_dataset(_write_json(tmp_path / "shared_lat.json", {"splits": shared_lat}), strict=True)
    assert rep_shared["modes"]["baseline_only"]["detection_latency_ms"]["mean_ms"] is None
    assert rep_shared["modes"]["baseline_only"]["detection_latency_ms"]["source"] == "not_measured_per_mode"


def test_schema_rejects_unknown_split_partial_logits_naive_ts_and_bad_image(tmp_path: Path) -> None:
    manifest = _base_four_splits()

    # Unknown split name in JSON
    bad_split = deepcopy(manifest)
    bad_split["extra_split"] = []
    with pytest.raises(ValueError, match="Invalid split"):
        evaluate_dataset(_write_json(tmp_path / "bad_split.json", {"splits": bad_split}))

    # Unknown split name in JSONL
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(json.dumps({"split": "mystery", "sample_id": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid split"):
        evaluate_dataset(bad_jsonl)

    # Partial ml_logits column across evaluated splits
    partial = deepcopy(manifest)
    partial["test"][0].pop("ml_logits")
    with pytest.raises(ValueError, match="Inconsistent ml_logits"):
        evaluate_dataset(_write_json(tmp_path / "partial.json", {"splits": partial}))

    # Naive timestamp without timezone
    naive = deepcopy(manifest)
    naive["test"][0]["timestamp_utc"] = "2026-01-04T00:00:00"
    with pytest.raises(ValueError, match="timezone"):
        validate_no_split_leakage(naive)

    # Duplicate sample_id across splits
    dup_id = deepcopy(manifest)
    dup_id["test"][0]["sample_id"] = "tr-0"
    with pytest.raises(ValueError, match="duplicate sample_id"):
        validate_no_split_leakage(dup_id)

    # Unreadable image file resolved relative to manifest dir
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not a valid png")
    img_manifest = deepcopy(manifest)
    img_manifest["test"][0].pop("dhash")
    img_manifest["test"][0]["image_path"] = "corrupt.png"
    with pytest.raises(ValueError, match="Unreadable image"):
        evaluate_dataset(_write_json(tmp_path / "bad_img.json", {"splits": img_manifest}))


def test_jsonl_manifest_and_relative_image_paths(tmp_path: Path) -> None:
    sub = tmp_path / "bundle"
    imgs = sub / "imgs"
    sub.mkdir()
    _make_png(imgs / "tr0.png", (10, 10, 10))
    _make_png(imgs / "tr1.png", (240, 20, 20))

    manifest = _base_four_splits()
    lines: list[str] = []
    for sp, rows in manifest.items():
        for r in rows:
            item = dict(r)
            item["split"] = sp
            if item["sample_id"] == "tr-0":
                item.pop("dhash")
                # Distinct gradient image to guarantee non-zero dHash separation
                im = Image.new("RGB", (64, 32))
                for x in range(64):
                    for y in range(32):
                        im.putpixel((x, y), ((x * 4) % 256, (y * 7) % 256, ((x + y) * 3) % 256))
                im.save(imgs / "tr0.png")
                item["image_path"] = "imgs/tr0.png"
            lines.append(json.dumps(item))

    jsonl_path = sub / "dataset.jsonl"
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Run from an unrelated cwd to prove image_path resolves relative to manifest dir
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent.parent / "checker.py"), "evaluate", "--manifest", str(jsonl_path), "--strict", "--json"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["leakage_checks"]["near_duplicate_checked"] is True
    assert parsed["leakage_checks"]["checked_samples"] == 9
    assert parsed["leakage_checks"]["rejected_samples"] == 0


def test_leakage_content_hash_incident_causality_and_protocol_a(tmp_path: Path) -> None:
    # 1. Cross-split content_sha256 overlap blocked
    dup_hash = _base_four_splits()
    dup_hash["test"][0]["content_sha256"] = dup_hash["train"][0]["content_sha256"]
    with pytest.raises(LeakageError, match="CONTENT_HASH_OVERLAP") as exc_ch:
        validate_no_split_leakage(dup_hash)
    assert exc_ch.value.rejected_samples >= 2

    # 2. Cross-split incident_id overlap blocked
    dup_inc = _base_four_splits()
    dup_inc["test"][1]["incident_id"] = dup_inc["val"][1]["incident_id"]
    with pytest.raises(LeakageError, match="INCIDENT_OVERLAP"):
        validate_no_split_leakage(dup_inc)

    # 3. Baseline approved AFTER incident start violates causality
    bad_bl = _base_four_splits()
    bad_bl["test"][1]["baseline_approved_at_utc"] = "2026-01-04T01:02:00Z"
    with pytest.raises(LeakageError, match="BASELINE_CAUSALITY_VIOLATION"):
        validate_no_split_leakage(bad_bl)

    # 4. Protocol A allows known sites across splits ONLY with temporal ordering enforced
    proto_a = _base_four_splits()
    for rows in proto_a.values():
        for r in rows:
            r["site_id"] = "shared-known-site"
    with pytest.raises(LeakageError, match="SITE_OVERLAP"):
        validate_no_split_leakage(proto_a, protocol="protocol_b_new_sites")
    with pytest.raises(ValueError, match="enforce_temporal"):
        validate_no_split_leakage(proto_a, protocol="protocol_a_known_sites_future", enforce_temporal=False)

    res_a = validate_no_split_leakage(proto_a, protocol="protocol_a_known_sites_future", enforce_temporal=True)
    assert res_a["protocol"] == "protocol_a_known_sites_future"
    assert res_a["site_disjoint"] is False
    assert res_a["temporal_ordered"] is True


def test_cluster_bootstrap_ci_computed_with_ten_sites(tmp_path: Path) -> None:
    manifest = _base_four_splits()
    test_rows: list[dict[str, object]] = []
    for idx in range(10):
        # Alternate clean/defaced across 10 unique sites
        y = idx % 2
        dhash_val = ((idx + 20) * 0x09172B3D4E5F6173) & ((1 << 64) - 1)
        test_rows.append(
            {
                "sample_id": f"te-ci-{idx}",
                "site_id": f"site-ci-{idx}",
                "timestamp_utc": f"2026-01-05T{idx:02d}:00:00Z",
                "dhash": f"{dhash_val:016x}",
                "label": y,
                "baseline_score": 0.9 if y == 1 else 0.1,
                "ml_logits": [-3.0, 3.0] if y == 1 else [3.0, -3.0],
                "mode_latency_ms": {"baseline_only": 100.0 + idx, "ml_only": 300.0 + idx, "hybrid": 350.0 + idx},
            }
        )
    manifest["test"] = test_rows
    rep = evaluate_dataset(_write_json(tmp_path / "ci10.json", {"splits": manifest}), strict=True)
    ci = rep["modes"]["baseline_only"]["cluster_ci_95"]
    assert ci["status"] == "COMPUTED"
    assert ci["site_count"] == 10
    assert len(ci["f1"]) == 2 and ci["f1"][0] <= ci["f1"][1]


def test_offline_replay_ablation_feature_audit_and_cli(tmp_path: Path) -> None:
    _make_png(tmp_path / "base_clean.png", (245, 245, 245))
    _make_png(tmp_path / "curr_clean.png", (245, 245, 245))
    _make_png(tmp_path / "curr_deface.png", (20, 20, 20))

    bundle = {
        "samples": [
            {
                "sample_id": "r-clean",
                "label": 0,
                "runtime_verdict": "UNCHANGED",
                "baseline": {
                    "viewport_path": "base_clean.png",
                    "title": "Official Portal",
                    "visible_text": "Official portal homepage with verified announcements.",
                    "html": "<html><body><main><h1>Official Portal</h1><p>Content</p></main></body></html>",
                },
                "current": {
                    "viewport_path": "curr_clean.png",
                    "title": "Official Portal",
                    "visible_text": "Official portal homepage with verified announcements.",
                    "html": "<html><body><main><h1>Official Portal</h1><p>Content</p></main></body></html>",
                },
            },
            {
                "sample_id": "r-deface",
                "label": 1,
                "runtime_verdict": "REVIEW",
                "baseline": {
                    "viewport_path": "base_clean.png",
                    "title": "Official Portal",
                    "visible_text": "Official portal homepage with verified announcements.",
                    "html": "<html><body><main><h1>Official Portal</h1><p>Content</p></main></body></html>",
                },
                "current": {
                    "viewport_path": "curr_deface.png",
                    "title": "Hacked Site",
                    "visible_text": "Hacked by phantom crew",
                    "html": "<html><body><div><h1>Hacked</h1></div></body></html>",
                },
            },
        ]
    }
    bundle_path = _write_json(tmp_path / "replay.json", bundle)
    report = replay_bundle(bundle_path, include_ablation=True)
    assert report["score_source"] == "runtime_replay"
    assert report["runtime_parity"]["all_matched"] is True
    assert report["feature_usage_audit"] == FEATURE_USAGE_AUDIT
    assert "ms_ssim" in report["feature_usage_audit"]["telemetry_only_not_gating_decision"]
    assert report["ablation"]["available"] is True
    assert "ms_ssim_anomaly" in report["ablation"]["groups"]
    assert "dom_pqgram_distance" in report["ablation"]["groups"]

    # CLI check
    proc = subprocess.run(
        [sys.executable, "checker.py", "replay", "--manifest", str(bundle_path), "--ablation", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["runtime_parity"]["checked"] == 2
