"""Comprehensive P6A tests for lifecycle edge cases, CLI, real MonitorEngine events,
replay verdict/reason parity, raw corpus quarantine, deterministic Protocol A/B splitting,
lockfile tamper detection, and test-set isolation from tuned thresholds/temperature/qhat.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from web_deface_detect.config import (
    AlertsConfig,
    AppConfig,
    MLConfig,
    PolicyConfig,
    RenderConfig,
    StorageConfig,
    TargetConfig,
    ThresholdsConfig,
)
from web_deface_detect.dataset_prep import plan_corpus_split, validate_raw_corpus, verify_split_lock
from web_deface_detect.decision import DecisionResult
from web_deface_detect.engine import MonitorEngine
from web_deface_detect.eval_harness import evaluate_dataset
from web_deface_detect.incidents import process_incident_state
from web_deface_detect.lifecycle_eval import evaluate_runtime_lifecycle
from web_deface_detect.replay import replay_bundle
from web_deface_detect.storage import MonitorStore


def _write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _ts(h: int, m: int = 0, s: int = 0) -> str:
    return f"2026-02-01T{h:02d}:{m:02d}:{s:02d}Z"


# ---- 1. Lifecycle edge cases & explicit overlap attribution ----


def test_lifecycle_observability_outage_boundaries_and_explicit_attribution() -> None:
    windows = [
        {"site_id": "A", "start_utc": _ts(0), "end_utc": _ts(12)},
        {"site_id": "ZERO_EV", "start_utc": _ts(0), "end_utc": _ts(0, 0, 1)},  # 1s interval, zero events
    ]
    outages = [{"site_id": "A", "start_utc": _ts(2), "end_utc": _ts(4)}]

    # OPEN exactly at outage end (04:00:00Z) is COVERED because outage is half-open [02, 04)
    ev_at_outage_end = [
        {
            "event_id": "e1",
            "target_id": "A",
            "incident_id": "i1",
            "incident_kind": "CONTENT",
            "incident_action": "OPEN",
            "timestamp_utc": _ts(4),
        }
    ]
    gt = [
        {"site_id": "A", "incident_id": "obs_partial", "started_at_utc": _ts(3), "ended_at_utc": _ts(5)},
        {"site_id": "A", "incident_id": "unobs", "started_at_utc": _ts(2, 5), "ended_at_utc": _ts(2, 50)},
        {"site_id": "A", "incident_id": "open_end_missed", "started_at_utc": _ts(9)},
    ]
    res = evaluate_runtime_lifecycle(
        ev_at_outage_end,
        ground_truth_incidents=gt,
        monitoring_windows=windows,
        outage_windows=outages,
    )
    assert res["detected_incidents"] == 1
    assert res["missed_incidents"] == 2
    assert res["partially_observed_incidents"] == 1
    assert res["unobserved_incidents"] == 1
    assert res["observed_incidents"] == 1
    assert res["missed_observed_incidents"] == 1
    assert res["false_alert_opens"] == 0

    # OPEN exactly at outage start (02:00:00Z) is UNCOVERED -> rejected
    ev_at_outage_start = [
        {
            "event_id": "e_bad",
            "target_id": "A",
            "incident_id": "i_bad",
            "incident_kind": "CONTENT",
            "incident_action": "OPEN",
            "timestamp_utc": _ts(2),
        }
    ]
    with pytest.raises(ValueError, match="outside effective coverage"):
        evaluate_runtime_lifecycle(ev_at_outage_start, monitoring_windows=windows, outage_windows=outages)

    # Overlapping ground truth succeeds ONLY when explicit attribution is supplied
    gt_overlap = [
        {"site_id": "A", "incident_id": "gt_long", "started_at_utc": _ts(5), "ended_at_utc": _ts(10)},
        {"site_id": "A", "incident_id": "gt_short", "started_at_utc": _ts(6), "ended_at_utc": _ts(8)},
    ]
    ev_ov = [
        {
            "event_id": "e_ov",
            "target_id": "A",
            "incident_id": "i_ov",
            "incident_kind": "CONTENT",
            "incident_action": "OPEN",
            "timestamp_utc": _ts(7),
        }
    ]
    with pytest.raises(ValueError, match="explicit event attribution"):
        evaluate_runtime_lifecycle(ev_ov, ground_truth_incidents=gt_overlap, monitoring_windows=windows)

    res_attr = evaluate_runtime_lifecycle(
        ev_ov,
        ground_truth_incidents=gt_overlap,
        monitoring_windows=windows,
        event_attributions={"e_ov": "gt_short"},
    )
    assert res_attr["detected_incidents"] == 1
    assert res_attr["time_to_first_open_sec"]["mean_sec"] == 3600.0

    # Confirmed empty ground truth [] vs missing None
    res_empty = evaluate_runtime_lifecycle(ev_at_outage_end, ground_truth_incidents=[], monitoring_windows=windows)
    assert res_empty["ground_truth_available"] is True
    assert res_empty["ground_truth_confirmed_empty"] is True
    assert res_empty["false_alert_opens"] == 1

    res_none = evaluate_runtime_lifecycle(ev_at_outage_end, ground_truth_incidents=None, monitoring_windows=windows)
    assert res_none["ground_truth_available"] is False
    assert res_none["ground_truth_confirmed_empty"] is False
    assert res_none["operational_rate_reason"] == "MISSING_GROUND_TRUTH_INCIDENTS"


def test_real_runtime_incident_events_via_lifecycle_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "monitor.db"
    events_jsonl = tmp_path / "events.jsonl"
    cfg = AppConfig(
        targets=(TargetConfig(id="site-a", url="https://example.org"),),
        render=RenderConfig(),
        policy=PolicyConfig(),
        thresholds=ThresholdsConfig(recovery_consecutive_clean=1),
        ml=MLConfig(enabled=False),
        storage=StorageConfig(
            data_dir=str(tmp_path),
            db_path=str(db_path),
            evidence_dir=str(tmp_path / "ev"),
            events_jsonl_path=str(events_jsonl),
        ),
        alerts=AlertsConfig(console_enabled=False, jsonl_enabled=True),
    )
    emitted: list[dict] = []
    # Produce real OPEN -> UPDATE -> RECOVERED -> OPEN transitions via process_incident_state
    with MonitorStore(db_path) as store:
        _ = MonitorEngine(cfg, store)
        steps = [
            (
                "2026-02-01T01:00:00Z",
                DecisionResult("OK", "SUSPECTED_DEFACEMENT", "DISABLED", ["VISUAL_MAJOR_CHANGE"], {}, {}, "1.0.0", "bl1", severity="HIGH", stable_change_signature="sigA"),
            ),
            (
                "2026-02-01T01:10:00Z",
                DecisionResult("OK", "SUSPECTED_DEFACEMENT", "DISABLED", ["SUSPICIOUS_IFRAME_ADDED"], {}, {}, "1.0.0", "bl1", severity="HIGH", stable_change_signature="sigB"),
            ),
            (
                "2026-02-01T02:00:00Z",
                DecisionResult("OK", "UNCHANGED", "DISABLED", ["MATCHES_BASELINE"], {}, {}, "1.0.0", "bl1", severity="NONE"),
            ),
            (
                "2026-02-01T05:00:00Z",
                DecisionResult("OK", "SUSPECTED_DEFACEMENT", "DISABLED", ["VISUAL_MAJOR_CHANGE"], {}, {}, "1.0.0", "bl1", severity="HIGH", stable_change_signature="sigC"),
            ),
        ]
        for idx, (ts_utc, dec) in enumerate(steps):
            _, trs = process_incident_state(
                store=store,
                target_id="site-a",
                scan_id=f"scn_{idx}",
                decision=dec,
                evidence_paths={},
                recovery_consecutive_clean=1,
            )
            for tr in trs:
                emitted.append(
                    {
                        "event_id": f"evt_{idx}_{tr.action}",
                        "target_id": "site-a",
                        "incident_id": tr.incident["incident_id"],
                        "incident_kind": tr.incident["incident_kind"],
                        "incident_action": tr.action,
                        "timestamp_utc": ts_utc,
                    }
                )

    events_jsonl.write_text("\n".join(json.dumps(e) for e in emitted) + "\n", encoding="utf-8")
    gt_path = _write(
        tmp_path / "gt.json",
        [
            {"site_id": "site-a", "incident_id": "gt-1", "started_at_utc": "2026-02-01T00:55:00Z", "ended_at_utc": "2026-02-01T01:30:00Z"},
            {"site_id": "site-a", "incident_id": "gt-2", "started_at_utc": "2026-02-01T04:50:00Z", "ended_at_utc": "2026-02-01T06:00:00Z"},
        ],
    )
    win_path = _write(
        tmp_path / "wins.json",
        [{"site_id": "site-a", "start_utc": "2026-02-01T00:00:00Z", "end_utc": "2026-02-02T00:00:00Z"}],
    )
    proc = subprocess.run(
        [
            sys.executable,
            "checker.py",
            "lifecycle",
            "--events",
            str(events_jsonl),
            "--ground-truth",
            str(gt_path),
            "--monitoring-windows",
            str(win_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(proc.stdout)
    # UPDATE must NOT count as new OPEN; reopen after RECOVERED counts as 2nd OPEN
    assert rep["unique_open_alerts"] == 2
    assert rep["update_events"] == 1
    assert rep["recovered_events"] == 1
    assert rep["detected_incidents"] == 2
    assert rep["false_alert_opens"] == 0


# ---- 2. Replay verdict vs reason-code parity & duplicate sample_id rejection ----


def test_replay_separates_verdict_and_reason_code_parity_and_rejects_dup_id(tmp_path: Path) -> None:
    Image.new("RGB", (64, 48), "white").save(tmp_path / "a.png")
    Image.new("RGB", (64, 48), "white").save(tmp_path / "b.png")
    bundle = {
        "samples": [
            {
                "sample_id": "s1",
                "runtime_verdict": "UNCHANGED",
                "runtime_reason_codes": ["WRONG_REASON_CODE"],
                "baseline": {"viewport_path": "a.png", "title": "Home", "visible_text": "Hello world"},
                "current": {"viewport_path": "b.png", "title": "Home", "visible_text": "Hello world"},
            }
        ]
    }
    rp = replay_bundle(_write(tmp_path / "r.json", bundle), include_ablation=False)["runtime_parity"]
    assert rp["verdict_all_matched"] is True
    assert rp["reason_code_all_matched"] is False
    assert rp["full_verdict_and_reasons_all_matched"] is False

    dup_bundle = {"samples": [bundle["samples"][0], deepcopy(bundle["samples"][0])]}
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        replay_bundle(_write(tmp_path / "dup.json", dup_bundle), include_ablation=False)


# ---- 3. Raw corpus validation, quarantine, synthetic separation & deterministic splitting ----


def test_raw_corpus_validation_quarantine_and_relative_artifact_hashing(tmp_path: Path) -> None:
    corpus_path = Path("docs/examples/p6a_synthetic_raw_corpus.json")
    rep = validate_raw_corpus(corpus_path)
    # raw-006 (HTTP_5XX capture_error) MUST be quarantined, NEVER turned into clean
    assert rep["counts"]["total_records"] == 8
    assert rep["counts"]["quarantined_records"] == 1
    assert rep["counts"]["eligible_records"] == 7
    assert rep["counts"]["synthetic_records"] == 8
    assert rep["counts"]["authorized_real_records"] == 0
    assert rep["eligibility"]["ready_for_real_world_p6_evaluation"] is False
    assert rep["quarantined"][0]["sample_id"] == "raw-006"

    # Missing usage_rights must be quarantined; relative local image/content hashed
    sub = tmp_path / "raw_local"
    sub.mkdir()
    Image.new("RGB", (48, 32), (10, 20, 30)).save(sub / "snap.png")
    (sub / "body.html").write_text("<html><body>hi</body></html>", encoding="utf-8")
    custom = {
        "schema_version": "1.0.0",
        "samples": [
            {
                "sample_id": "ok-1",
                "site_id": "s1",
                "timestamp_utc": "2026-01-01T00:00:00Z",
                "baseline_approved_at_utc": "2025-12-31T00:00:00Z",
                "capture_status": "OK",
                "raw_label": "clean",
                "source": "authorized_real",
                "usage_rights": "APPROVED_INTERNAL",
                "image_path": "snap.png",
                "content_path": "body.html",
            },
            {
                "sample_id": "no-rights",
                "site_id": "s2",
                "timestamp_utc": "2026-01-01T01:00:00Z",
                "baseline_approved_at_utc": "2025-12-31T00:00:00Z",
                "capture_status": "OK",
                "raw_label": "clean",
                "source": "authorized_real",
            },
        ],
    }
    res = validate_raw_corpus(_write(sub / "corpus.json", custom))
    assert res["counts"]["eligible_records"] == 1
    assert res["counts"]["quarantined_records"] == 1
    assert "MISSING_OR_UNCLEAR_USAGE_RIGHTS" in res["quarantined"][0]["reasons"]


def test_deterministic_split_permutation_invariance_cutoff_infeasible_and_lock(tmp_path: Path) -> None:
    orig = json.loads(Path("docs/examples/p6a_synthetic_raw_corpus.json").read_text(encoding="utf-8"))
    p_a = _write(tmp_path / "orig.json", orig)
    shuffled = deepcopy(orig)
    random.Random(99).shuffle(shuffled["samples"])
    p_b = _write(tmp_path / "shuffled.json", shuffled)

    lock_path = tmp_path / "split.lock.json"
    plan_1, _ = plan_corpus_split(p_a, protocol="protocol_b_new_sites", seed=42, lock_output_path=lock_path)
    plan_2, _ = plan_corpus_split(p_b, protocol="protocol_b_new_sites", seed=42)
    assert plan_1["feasible"] is True
    assert plan_1["split_ids"] == plan_2["split_ids"]
    assert plan_1["split_ids_sha256"] == plan_2["split_ids_sha256"]

    # Cutoff excludes post-cutoff records cleanly
    plan_cut, _ = plan_corpus_split(p_a, protocol="protocol_b_new_sites", cutoff_utc="2026-01-03T23:59:59Z")
    assert plan_cut["post_cutoff_excluded_count"] == 2
    assert plan_cut["feasible"] is False
    assert plan_cut["unallocated_count"] > 0

    # Lock verification passes before tamper, fails after tamper
    assert verify_split_lock(lock_path, p_a)["ok"] is True
    tampered = deepcopy(orig)
    tampered["samples"][0]["raw_label"] = "confirmed_defacement"
    p_tamper = _write(tmp_path / "tampered.json", tampered)
    assert verify_split_lock(lock_path, p_tamper)["ok"] is False

    # Protocol A on disjoint sites is infeasible (never loosens rules!)
    plan_pa, _ = plan_corpus_split(p_a, protocol="protocol_a_known_sites_future", seed=42)
    assert plan_pa["feasible"] is False
    assert any("PROTOCOL_A_NO_PRIOR_HISTORY_FOR_TEST_SITE" in r for r in plan_pa["blocking_reasons"])


def test_mutating_test_split_never_changes_threshold_temperature_or_qhat(tmp_path: Path) -> None:
    d1 = json.loads(Path("docs/examples/p5_demo_manifest.json").read_text(encoding="utf-8"))
    d2 = deepcopy(d1)
    d2["splits"]["test"][0]["baseline_score"] = 0.99
    d2["splits"]["test"][1]["baseline_score"] = 0.01
    d2["splits"]["test"][0]["ml_logits"].reverse()
    d2["splits"]["test"][1]["ml_logits"].reverse()

    r1 = evaluate_dataset(_write(tmp_path / "m1.json", d1), strict=True)
    r2 = evaluate_dataset(_write(tmp_path / "m2.json", d2), strict=True)
    assert r1["calibration"]["temperature"] == r2["calibration"]["temperature"]
    assert r1["calibration"]["conformal_qhat"] == r2["calibration"]["conformal_qhat"]
    for mode in ("baseline_only", "ml_only", "hybrid"):
        assert r1["modes"][mode]["validation_threshold"] == r2["modes"][mode]["validation_threshold"]
        assert "deprecated_fields" in r1["modes"][mode]
