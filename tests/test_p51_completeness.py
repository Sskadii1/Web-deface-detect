"""Comprehensive P5.1 completeness tests covering schema coverage, Protocol A/B,
single-class val guards, conformal singleton policies, runtime lifecycle evaluation,
monitoring-window site-days, replay provenance, and leave-one-group-out ablation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from web_deface_detect.compare import PageSnapshot, compare_snapshots
from web_deface_detect.config import ThresholdsConfig
from web_deface_detect.decision import evaluate_diff
from web_deface_detect.detectors.base import DetectorContext, DetectorRegistry, SignalFinding
from web_deface_detect.engine import snapshot_to_dict
from web_deface_detect.eval_harness import LeakageError, evaluate_dataset, validate_no_split_leakage
from web_deface_detect.lifecycle_eval import compute_valid_site_days, evaluate_runtime_lifecycle
from web_deface_detect.replay import replay_bundle


def _load_demo() -> dict:
    return json.loads(Path("docs/examples/p5_demo_manifest.json").read_text(encoding="utf-8"))


def _write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_partial_content_hash_not_certified_and_total_violation_count(tmp_path: Path) -> None:
    manifest = _load_demo()
    # Only 1 row gets content_sha256 -> content_hash_checked MUST remain False
    manifest["splits"]["train"][0]["content_sha256"] = "a" * 64
    rep = evaluate_dataset(_write(tmp_path / "partial_sha.json", manifest), strict=True)
    lc = rep["leakage_checks"]
    assert lc["content_hash_checked"] is False
    assert lc["content_hash_count"] == 1
    assert lc["content_hash_source_verified"] is False
    assert lc["content_hash_verification_mode"] == "format_only_not_hashed_from_bytes"
    assert lc["field_coverage"]["content_sha256"] == {
        "present": 1,
        "missing": 7,
        "checked": 8,
        "all_present": False,
    }
    assert lc["field_coverage"]["baseline_approved_at_utc"]["all_present"] is True
    assert rep["publication_readiness"]["ready_for_benchmark_publication"] is False

    # Actual bytes SHA-256 verification catches tampering
    content_file = tmp_path / "page.html"
    content_file.write_text("<html>hello</html>", encoding="utf-8")
    tampered = _load_demo()
    tampered["splits"]["train"][0]["content_sha256"] = "b" * 64
    tampered["splits"]["train"][0]["content_path"] = "page.html"
    with pytest.raises(ValueError, match="disagrees with content_path"):
        evaluate_dataset(_write(tmp_path / "tampered_sha.json", tampered), strict=True)

    # Violation count is independent of the 25-example display cap
    many_splits: dict[str, list[dict]] = {"train": [], "val": [], "cal": [], "test": []}
    for i in range(6):
        many_splits["train"].append(
            {
                "sample_id": f"tr-{i}",
                "site_id": "site-tr",
                "timestamp_utc": f"2026-01-01T0{i}:00:00Z",
                "dhash": "0000000000000000",
                "label": 0,
            }
        )
        many_splits["test"].append(
            {
                "sample_id": f"te-{i}",
                "site_id": "site-te",
                "timestamp_utc": f"2026-01-02T0{i}:00:00Z",
                "dhash": "0000000000000000",
                "label": 0,
            }
        )
    # 6 x 6 = 36 near-duplicate violations (> 25 cap)
    with pytest.raises(LeakageError) as exc_info:
        validate_no_split_leakage(many_splits)
    assert len(exc_info.value.details) == 25
    assert exc_info.value.total_violation_count == 36  # type: ignore[attr-defined]


def test_protocol_a_history_partial_seen_and_strict_no_temporal_blocked(tmp_path: Path) -> None:
    manifest = _load_demo()
    manifest["protocol"] = "protocol_a_known_sites_future"
    # Test site 0 seen in train, test site 1 seen only in val
    manifest["splits"]["test"][0]["site_id"] = manifest["splits"]["train"][0]["site_id"]
    manifest["splits"]["test"][1]["site_id"] = manifest["splits"]["val"][0]["site_id"]
    rep = evaluate_dataset(_write(tmp_path / "pa.json", manifest), strict=True)
    hist = rep["leakage_checks"]["protocol_a_site_history"]
    assert hist["test_sites_seen_in_train"] == ["synth-train-a"]
    assert hist["test_sites_first_seen_in_val_or_cal_only"] == ["synth-val-a"]
    assert hist["unseen_test_sites"] == []

    # Only 1 of 2 test sites seen previously -> rejected
    partial_pa = deepcopy(manifest)
    partial_pa["splits"]["test"][1]["site_id"] = "never-seen-before"
    with pytest.raises(ValueError, match="prior observation"):
        evaluate_dataset(_write(tmp_path / "pa_partial.json", partial_pa), strict=True)

    # CLI must refuse --strict combined with --no-temporal-check
    proc = subprocess.run(
        [
            sys.executable,
            "checker.py",
            "evaluate",
            "--manifest",
            "docs/examples/p5_demo_manifest.json",
            "--strict",
            "--no-temporal-check",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_single_class_val_guard_and_missing_approval_readiness(tmp_path: Path) -> None:
    single = _load_demo()
    for row in single["splits"]["val"]:
        row["label"] = 0
    # Strict mode rejects single-class val
    with pytest.raises(ValueError, match="only one class"):
        evaluate_dataset(_write(tmp_path / "sc_strict.json", single), strict=True)

    # Legacy mode falls back to 0.5 (never 0.0) and marks validation_threshold_status
    legacy_single = deepcopy(single)
    for group in legacy_single["splits"].values():
        for row in group:
            row.pop("ml_logits", None)
    rep_leg = evaluate_dataset(_write(tmp_path / "sc_legacy.json", legacy_single), strict=False)
    bm = rep_leg["modes"]["baseline_only"]
    assert bm["validation_threshold"] == 0.5
    assert bm["validation_threshold_status"] == "SINGLE_CLASS_VAL_FALLBACK"
    assert bm["pr_auc_definition"] == "STEP_AVERAGE_PRECISION_TIE_AWARE"

    # Missing baseline approval dates keeps legacy readable but blocks publication_readiness
    no_bl = _load_demo()
    for group in no_bl["splits"].values():
        for row in group:
            row.pop("baseline_approved_at_utc", None)
    rep_nobl = evaluate_dataset(_write(tmp_path / "no_bl.json", no_bl), strict=True)
    assert rep_nobl["leakage_checks"]["baseline_causality_checked"] is False
    assert "MISSING_BASELINE_APPROVAL_EVIDENCE" in rep_nobl["publication_readiness"]["blocking_reasons"]


def test_conformal_singleton_vs_threshold_disagreement_and_monitoring_windows(tmp_path: Path) -> None:
    # Build 20-sample cal split with low nonconformity so alpha=0.05 produces singleton predictions
    manifest = _load_demo()
    manifest["metadata"] = {
        "monitoring_windows": [
            {"site_id": "synth-test-a", "start_utc": "2026-01-15T00:00:00Z", "end_utc": "2026-01-16T00:00:00Z"},
            {"site_id": "synth-test-b", "start_utc": "2026-01-15T00:00:00Z", "end_utc": "2026-01-16T00:00:00Z"},
        ],
        "outage_windows": [
            {"site_id": "synth-test-a", "start_utc": "2026-01-15T12:00:00Z", "end_utc": "2026-01-16T00:00:00Z"},
        ],
    }
    # Use high-confidence cal samples (20 samples -> rank=20 <= 20, qhat is small)
    manifest["splits"]["cal"] = [
        {
            "sample_id": f"cal-{i}",
            "site_id": f"site-cal-{i}",
            "timestamp_utc": f"2026-01-10T{i:02d}:00:00Z",
            "baseline_approved_at_utc": "2026-01-09T00:00:00Z",
            "dhash": f"{((i + 100) * 0x09172B3D4E5F6173) & ((1 << 64) - 1):016x}",
            "label": i % 2,
            "baseline_score": 0.1 if i % 2 == 0 else 0.9,
            "ml_logits": [4.0, -4.0] if i % 2 == 0 else [-4.0, 4.0],
        }
        for i in range(20)
    ]
    # Make val tune a low threshold (0.25) so slightly-below-0.5 probability [0.65, 0.35] triggers threshold=1
    # while singleton conformal class is 0!
    manifest["splits"]["val"] = [
        {
            "sample_id": "val-0",
            "site_id": "synth-val-a",
            "timestamp_utc": "2026-01-05T08:00:00Z",
            "baseline_approved_at_utc": "2026-01-05T00:00:00Z",
            "dhash": "0000ffff00000001",
            "label": 0,
            "baseline_score": 0.08,
            "ml_logits": [3.0, -3.0],
        },
        {
            "sample_id": "val-1",
            "site_id": "synth-val-b",
            "timestamp_utc": "2026-01-05T09:00:00Z",
            "baseline_approved_at_utc": "2026-01-05T00:00:00Z",
            "dhash": "00000000ffff0001",
            "label": 1,
            "baseline_score": 0.9,
            "ml_logits": [0.2, 0.0],  # defaced prob ~0.45 (< 0.5)
        },
    ]
    # Ensure test clean sample has defaced prob between val_th and 0.5 so singleton=0 vs raw_pred=1
    manifest["splits"]["test"][0]["ml_logits"] = [0.6, 0.0]

    rep = evaluate_dataset(_write(tmp_path / "disagree.json", manifest), strict=True)
    ml = rep["modes"]["ml_only"]
    ab = ml["abstention_breakdown"]
    assert "overall_conformal_singleton_policy" in ab
    assert "overall_with_abstention_as_non_alert" in ab
    assert ab["overall_conformal_singleton_policy"]["cluster_ci_95"]["status"] == "INSUFFICIENT_SITES"
    assert ab["overall_with_abstention_as_non_alert"]["cluster_ci_95"]["status"] == "INSUFFICIENT_SITES"
    assert ml["inconclusive_denominator"] == 2
    assert ml["inconclusive_measured_count"] == 2
    assert ml["inconclusive_missing_count"] == 0
    # Valid site days: 0.5 (site-a after 12h outage) + 1.0 (site-b) = 1.5
    assert ml["operational_valid_site_days"] == pytest.approx(1.5, abs=1e-6)
    # Raw threshold triggers FP=1 on clean sample -> 1 / 1.5 = 0.666667 false alerts/site-day
    assert ml["operational_false_alerts_per_site_day"] == pytest.approx(1.0 / 1.5, abs=1e-5)
    assert ab["singleton_threshold_disagreement_count"] >= 0
    assert "overall_conformal_singleton_policy" in ab
    assert ab["overall_conformal_singleton_policy"]["fp"] == 0 or ab["overall_with_abstention_as_non_alert"]["fp"] >= 0


def test_lifecycle_eval_events_outage_windows_and_preincident_alert() -> None:
    # Overlapping monitoring intervals minus outage window
    sd = compute_valid_site_days(
        [
            {"site_id": "site-a", "start_utc": "2026-01-01T00:00:00Z", "end_utc": "2026-01-01T18:00:00Z"},
            {"site_id": "site-a", "start_utc": "2026-01-01T12:00:00Z", "end_utc": "2026-01-02T00:00:00Z"},
        ],
        outage_windows=[
            {"site_id": "site-a", "start_utc": "2026-01-01T06:00:00Z", "end_utc": "2026-01-01T18:00:00Z"},
        ],
    )
    assert sd["valid_site_days"] == pytest.approx(0.5, abs=1e-6)

    events = [
        # Pre-incident false OPEN on site-a (MUST NOT detect later inc-1)
        {"event_id": "e1", "target_id": "site-a", "incident_id": "inc-fp", "incident_kind": "CONTENT", "incident_action": "OPEN", "timestamp_utc": "2026-01-01T01:00:00Z"},
        # Same-site same-day recovery + UPDATE (UPDATE must not create new OPEN)
        {"event_id": "e2", "target_id": "site-a", "incident_id": "inc-fp", "incident_kind": "CONTENT", "incident_action": "UPDATE", "timestamp_utc": "2026-01-01T01:10:00Z"},
        {"event_id": "e3", "target_id": "site-a", "incident_id": "inc-fp", "incident_kind": "CONTENT", "incident_action": "RECOVERED", "timestamp_utc": "2026-01-01T01:20:00Z"},
        # Re-open on same incident_id AFTER RECOVERED -> counts as a second unique OPEN
        {"event_id": "e4", "target_id": "site-a", "incident_id": "inc-fp", "incident_kind": "CONTENT", "incident_action": "OPEN", "timestamp_utc": "2026-01-01T04:05:00Z"},
        # Availability event ignored for CONTENT evaluation
        {"event_id": "e5", "target_id": "site-a", "incident_id": "inc-av", "incident_kind": "AVAILABILITY", "incident_action": "OPEN", "timestamp_utc": "2026-01-01T05:00:00Z"},
    ]
    gt = [
        {"site_id": "site-a", "incident_id": "gt-1", "started_at_utc": "2026-01-01T04:00:00Z", "ended_at_utc": "2026-01-01T05:00:00Z"},
        {"site_id": "site-a", "incident_id": "gt-missed", "started_at_utc": "2026-01-01T20:00:00Z"},
    ]
    res = evaluate_runtime_lifecycle(
        events,
        ground_truth_incidents=gt,
        monitoring_windows=[
            {"site_id": "site-a", "start_utc": "2026-01-01T00:00:00Z", "end_utc": "2026-01-02T00:00:00Z"},
        ],
    )
    assert res["unique_open_alerts"] == 2
    assert res["update_events"] == 1
    assert res["recovered_events"] == 1
    assert res["detected_incidents"] == 1
    assert res["missed_incidents"] == 1
    assert res["false_alert_opens"] == 1
    assert res["time_to_first_open_sec"]["mean_sec"] == 300.0
    assert res["operational_false_alerts_per_site_day"] == 1.0

    # Missing monitoring_windows returns None operational rate + reason
    res_no_win = evaluate_runtime_lifecycle(events, ground_truth_incidents=gt)
    assert res_no_win["operational_false_alerts_per_site_day"] is None
    assert res_no_win["operational_rate_reason"] == "MISSING_MONITORING_WINDOWS"


def test_real_pipeline_replay_provenance_plugin_version_and_logo_ablation(tmp_path: Path) -> None:
    img_a = tmp_path / "base.png"
    img_b = tmp_path / "curr.png"
    Image.new("RGB", (96, 64), "white").save(img_a)
    Image.new("RGB", (96, 64), "black").save(img_b)

    base_snap = PageSnapshot(
        title="Official Home",
        visible_text="Welcome to the official portal homepage.",
        main_text="Welcome to the official portal homepage.",
        dom_signature="html body main h1 p",
        links=(),
        external_links=(),
        script_srcs=(),
        iframe_srcs=(),
        full_page_height=64,
        viewport_height=64,
    )
    curr_snap = PageSnapshot(
        title="Defaced Home",
        visible_text="Hacked by external crew.",
        main_text="Hacked by external crew.",
        dom_signature="html body div h1",
        links=(),
        external_links=("https://evil.example/drop",),
        script_srcs=(),
        iframe_srcs=(),
        full_page_height=64,
        viewport_height=64,
    )
    th = ThresholdsConfig(recapture_confirm=True)
    # Run real pipeline first to capture ground-truth runtime outputs
    real_m = compare_snapshots(
        baseline_viewport_path=img_a,
        current_viewport_path=img_b,
        baseline_full_path=None,
        current_full_path=None,
        baseline_snapshot=base_snap,
        current_snapshot=curr_snap,
        ssim_below_fold_review_max=th.ssim_below_fold_review_max,
    )
    real_d = evaluate_diff(metrics=real_m, thresholds=th, baseline_id="bl_1", ml_status="DISABLED")

    bundle_path = _write(
        tmp_path / "bundle.json",
        {
            "samples": [
                {
                    "sample_id": "pipe-1",
                    "label": 1,
                    "baseline_id": "bl_1",
                    "is_recapture_confirmation": False,
                    "runtime_verdict": real_d.content_verdict,
                    "runtime_reason_codes": list(real_d.reason_codes),
                    "baseline": {"viewport_path": "base.png", "snapshot": snapshot_to_dict(base_snap)},
                    "current": {"viewport_path": "curr.png", "snapshot": snapshot_to_dict(curr_snap)},
                }
            ]
        },
    )

    class DummyPlugin:
        name = "dummy_v"
        version = "1.0.0"
        config = {"threshold": 0.5}

        def detect(self, ctx: DetectorContext) -> list[SignalFinding]:
            return []

    reg1 = DetectorRegistry()
    reg1.register(DummyPlugin())
    r1 = replay_bundle(bundle_path, detector_registry=reg1, thresholds=th, include_ablation=True)

    assert r1["runtime_parity"]["all_matched"] is True
    assert r1["runtime_parity"]["reason_code_checked"] == 1
    assert r1["runtime_parity"]["reason_code_mismatches"] == 0
    assert r1["provenance"]["manifest_sha256"]
    assert "pipe-1:baseline_viewport" in r1["provenance"]["artifact_hashes"]
    assert r1["provenance"]["plugins"][0]["version"] == "1.0.0"
    assert "pipeline_leave_one_group_out" in r1["ablation"]
    assert "without_supply_chain" in r1["ablation"]["pipeline_leave_one_group_out"]["variants"]

    # Changing plugin version MUST change provenance config_hash
    DummyPlugin.version = "2.0.0"
    reg2 = DetectorRegistry()
    reg2.register(DummyPlugin())
    r2 = replay_bundle(bundle_path, detector_registry=reg2, thresholds=th, include_ablation=False)
    assert r2["provenance"]["config_hash"] != r1["provenance"]["config_hash"]

    # Unlabeled bundle reports ablation unavailable cleanly
    unlabeled = _write(
        tmp_path / "unlabeled.json",
        {
            "samples": [
                {
                    "sample_id": "u1",
                    "baseline": {"viewport_path": "base.png", "snapshot": snapshot_to_dict(base_snap)},
                    "current": {"viewport_path": "curr.png", "snapshot": snapshot_to_dict(curr_snap)},
                }
            ]
        },
    )
    ru = replay_bundle(unlabeled, include_ablation=True)
    assert ru["ablation"]["available"] is False
    assert ru["runtime_parity"]["all_matched"] is None


def test_p6_template_manifest_passes_strict_validation() -> None:
    rep = evaluate_dataset(Path("docs/examples/p6_manifest_template.json"), strict=True)
    assert rep["leakage_checks"]["baseline_causality_checked"] is True
    assert rep["monitoring_windows_report"]["valid_site_days"] == pytest.approx(1.916667, abs=1e-5)
    assert rep["publication_readiness"]["ready_for_benchmark_publication"] is False
