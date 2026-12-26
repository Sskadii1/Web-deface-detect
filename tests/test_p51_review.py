"""Independent offline P5.1 checks. Run from repo root, after copying into tests/."""

import json
from pathlib import Path

import pytest
from PIL import Image

from web_deface_detect.config import ThresholdsConfig
from web_deface_detect.eval_harness import evaluate_dataset
from web_deface_detect.replay import replay_bundle


@pytest.fixture
def demo():
    return json.loads(Path("docs/examples/p5_demo_manifest.json").read_text(encoding="utf-8"))


def evaluate(tmp_path, demo, **kwargs):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(demo), encoding="utf-8")
    return evaluate_dataset(path, strict=True, **kwargs)


def test_control_calibration_and_hybrid(tmp_path, demo):
    report = evaluate(tmp_path, demo)
    assert report["calibration"]["conformal_source"] == "cal"
    assert report["modes"]["hybrid"]["ece"] is None
    ml = report["modes"]["ml_only"]
    assert ml["conformal_abstain_count"] == 2
    assert ml["abstention_breakdown"]["overall_with_abstention_as_non_alert"]["recall"] == 0


def test_control_protocol_b_blocks_known_site(tmp_path, demo):
    s = demo["splits"]
    s["test"][0]["site_id"] = s["train"][0]["site_id"]
    with pytest.raises(ValueError, match="SITE_OVERLAP"):
        evaluate(tmp_path, demo)


def test_control_protocol_a_accepts_known_sites(tmp_path, demo):
    demo["protocol"] = "protocol_a_known_sites_future"
    for group in demo["splits"].values():
        for i, r in enumerate(group):
            r["site_id"] = f"known-{i}"
    assert evaluate(tmp_path, demo)["leakage_checks"]["temporal_ordered"]


def test_ap_is_invariant_to_order_inside_ties(tmp_path, demo):
    test = demo["splits"]["test"]
    for row in test:
        row["baseline_score"] = 0.5
    first = evaluate(tmp_path, demo)["modes"]["baseline_only"]["pr_auc"]
    test.reverse()
    second = evaluate(tmp_path, demo)["modes"]["baseline_only"]["pr_auc"]
    assert (first, second) == (0.5, 0.5)


def test_protocol_a_requires_prior_site(tmp_path, demo):
    demo["protocol"] = "protocol_a_known_sites_future"
    with pytest.raises(ValueError):
        evaluate(tmp_path, demo)


def test_no_causality_claim_without_approval_dates(tmp_path, demo):
    for group in demo["splits"].values():
        for row in group:
            row.pop("baseline_approved_at_utc")
    try:
        report = evaluate(tmp_path, demo)
    except ValueError:
        return
    assert not report["leakage_checks"]["baseline_causality_checked"]


def test_invalid_manifest_version(tmp_path, demo):
    demo["schema_version"] = "999.0.0"
    with pytest.raises(ValueError):
        evaluate(tmp_path, demo)


@pytest.mark.parametrize(
    "field,value",
    [
        ("content_sha256", "g" * 64),
        ("mode_latency_ms", {"ml_only": -1}),
        ("mode_inconclusive", {"baseline_only": "false"}),
        ("site_days", -1),
        ("image_path", "does_not_exist.png"),
        ("incident_started_at_utc", "2026-01-15T10:00:00Z"),
    ],
)
def test_strict_invalid_field(tmp_path, demo, field, value):
    demo["splits"]["test"][1][field] = value
    with pytest.raises(ValueError):
        evaluate(tmp_path, demo)


def test_cannot_hide_identical_png_behind_different_dhash(tmp_path, demo):
    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.png")
    for split in ("train", "test"):
        demo["splits"][split][0]["image_path"] = "a.png"
    with pytest.raises(ValueError):
        evaluate(tmp_path, demo)


def test_preincident_false_positive_cannot_detect_missed_incident(tmp_path, demo):
    early, actual = demo["splits"]["test"]
    early.update(
        site_id=actual["site_id"],
        incident_id=actual["incident_id"],
        incident_started_at_utc=actual["incident_started_at_utc"],
        baseline_score=0.95,
    )
    actual["baseline_score"] = 0.01
    try:
        metrics = evaluate(tmp_path, demo)["modes"]["baseline_only"]
    except ValueError:
        return
    assert metrics["tp"] == 0 and metrics["fp"] == 1
    inc = metrics["incident_metrics"]
    assert (
        inc["detected_incidents"],
        inc["false_alert_opens"],
        inc["time_to_first_open_sec"]["mean_sec"],
    ) == (0, 1, None)


def test_strict_does_not_copy_shared_inconclusive(tmp_path, demo):
    for row in demo["splits"]["test"]:
        del row["mode_inconclusive"]
        row["inconclusive"] = True
    metrics = evaluate(tmp_path, demo)["modes"]["baseline_only"]
    assert metrics["inconclusive_rate"] is None


def test_partial_flags_do_not_count_missing_as_decided(tmp_path, demo):
    test = demo["splits"]["test"]
    del test[0]["mode_inconclusive"]
    test[1]["mode_inconclusive"]["baseline_only"] = True
    m = evaluate(tmp_path, demo)["modes"]["baseline_only"]
    assert m["inconclusive_rate"] is None or (
        m["inconclusive_rate"] == 1.0 and m.get("inconclusive_measured_count") == 1
    )


def replay_data(tmp_path):
    Image.new("RGB", (96, 64), "white").save(tmp_path / "a.png")
    Image.new("RGB", (96, 64), "black").save(tmp_path / "b.png")
    return {
        "samples": [
            {
                "sample_id": "s1",
                "label": 1,
                "baseline": {"viewport_path": "a.png", "title": "News", "visible_text": "Local forecast"},
                "current": {"viewport_path": "b.png", "title": "Changed", "visible_text": "XXXXXXX"},
            }
        ]
    }


def replay(tmp_path, data, confirm=True):
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return replay_bundle(path, thresholds=ThresholdsConfig(recapture_confirm=confirm))


def test_control_wrong_verdict_is_mismatch(tmp_path):
    data = replay_data(tmp_path)
    data["samples"][0]["runtime_verdict"] = "UNCHANGED"
    assert replay(tmp_path, data)["runtime_parity"]["mismatches"] == 1


def test_no_runtime_verdict_cannot_certify_parity(tmp_path):
    parity = replay(tmp_path, replay_data(tmp_path))["runtime_parity"]
    assert parity["checked"] == 0
    assert parity["all_matched"] is not True


def test_partial_comparison_cannot_certify_parity(tmp_path):
    data = replay_data(tmp_path)
    data["samples"].append(dict(data["samples"][0], sample_id="s2", runtime_verdict="REVIEW"))
    parity = replay(tmp_path, data)["runtime_parity"]
    assert parity["checked"] == 1 and parity["mismatches"] == 0
    assert parity["all_matched"] is not True


def test_changed_decision_config_changes_digest(tmp_path):
    data = replay_data(tmp_path)
    a, b = replay(tmp_path, data, True), replay(tmp_path, data, False)
    assert a["samples"][0]["content_verdict"] != b["samples"][0]["content_verdict"]
    assert a["provenance"]["config_hash"] != b["provenance"]["config_hash"]


# New reporting contract for P5.1, additive to the pre-existing raw threshold metrics.
def test_conformal_incidents_after_abstaining(tmp_path, demo):
    ml = evaluate(tmp_path, demo)["modes"]["ml_only"]
    assert ml["conformal_abstain_rate"] == 1.0
    after = ml["abstention_breakdown"]["overall_with_abstention_as_non_alert"]
    assert after["incident_metrics"]["detected_incidents"] == 0
    assert after["incident_metrics"]["unique_open_alerts"] == 0
