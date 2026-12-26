"""Offline regression tests against the 8b8ae19 evaluation APIs. No network or ML model."""

import json
from pathlib import Path

import pytest

from web_deface_detect.eval_harness import evaluate_dataset
from web_deface_detect.lifecycle_eval import evaluate_runtime_lifecycle


def ts(hour):
    return f"2026-02-01T{hour:02d}:00:00Z"


def window(site="A", start=0, end=12):
    return dict(site_id=site, start_utc=ts(start), end_utc=ts(end))


def event(hour, uid="e1", site="A", incident="i1", action="OPEN"):
    return dict(
        event_id=uid,
        target_id=site,
        incident_id=incident,
        incident_kind="CONTENT",
        timestamp_utc=ts(hour),
        incident_action=action,
    )


def truth(uid="gt1", start=3, end=6):
    return dict(site_id="A", incident_id=uid, started_at_utc=ts(start), ended_at_utc=ts(end))


def run(events, gt=(), windows=None, gaps=()):
    return evaluate_runtime_lifecycle(
        events,
        ground_truth_incidents=list(gt),
        monitoring_windows=windows if windows is not None else [window()],
        outage_windows=list(gaps),
    )


def test_control_recovery_and_reopen():
    result = run([event(1), event(1), event(2, "e2", action="RECOVERED"), event(4, "e3")], [truth()])
    assert (result["unique_open_alerts"], result["detected_incidents"], result["false_alert_opens"]) == (
        2,
        1,
        1,
    )
    assert result["operational_false_alerts_per_site_day"] == 2
    assert result["time_to_first_open_sec"]["mean_sec"] == 3600


def test_control_distinct_sites_can_share_event_id():
    r = run([event(1), event(1, site="B")], windows=[window(), window(site="B")])
    assert r["operational_false_alerts_per_site_day"] == 2


@pytest.mark.parametrize(
    "item", [event(3), event(12), event(1, site="B")], ids=["outage", "exclusive_end", "wrong_site"]
)
def test_uncovered_open_cannot_inflate_monitored_rate(item):
    try:
        r = run([item], gaps=[window(start=2, end=4)])
    except ValueError:
        return
    assert r["operational_false_alerts_per_site_day"] in (None, 0.0)


def test_duplicate_truth_is_rejected_or_deduplicated():
    try:
        r = run([event(4)], [truth(), truth()])
    except ValueError:
        return
    assert (r["true_incidents"], r["incident_recall"]) == (1, 1.0)


def test_overlapping_truth_does_not_depend_on_manifest_order():
    short, long = truth(), truth("gt2", 2, 10)
    opens = [event(4), event(8, "e2", incident="i2")]
    try:
        a, b = (run(opens, order) for order in ([long, short], [short, long]))
    except ValueError:
        return
    assert a["incident_recall"] == b["incident_recall"]


def test_bad_open_identity_cannot_be_reported_as_zero_false_alerts():
    with pytest.raises(ValueError):
        run([event(1, incident="")])


def test_conflicting_event_reuse_is_not_a_duplicate():
    with pytest.raises(ValueError):
        run([event(1), event(2, action="RECOVERED")])


def evaluate(tmp_path, data):
    p = tmp_path / "input.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return evaluate_dataset(p, strict=True)


def test_inapplicable_windows_cannot_produce_operational_rate(tmp_path):
    d = json.loads(Path("docs/examples/p6_manifest_template.json").read_text(encoding="utf-8"))
    d["metadata"]["monitoring_windows"] = [window(site="unrelated")]
    d["metadata"]["outage_windows"] = []
    d["splits"]["test"][0]["baseline_score"] = 0.99
    try:
        mode = evaluate(tmp_path, d)["modes"]["baseline_only"]
    except ValueError:
        return
    assert mode["operational_false_alerts_per_site_day"] is None


def test_protocol_a_prior_observation_is_strictly_earlier(tmp_path):
    d = json.loads(Path("docs/examples/p5_demo_manifest.json").read_text(encoding="utf-8"))
    d["protocol"] = "protocol_a_known_sites_future"
    s = d["splits"]
    s["cal"][1]["site_id"] = s["test"][0]["site_id"]
    s["cal"][1]["timestamp_utc"] = s["test"][0]["timestamp_utc"]
    s["test"][1]["site_id"] = s["train"][1]["site_id"]
    with pytest.raises(ValueError):
        evaluate(tmp_path, d)


def test_control_real_singleton_disagreement(tmp_path):
    d = json.loads(Path("docs/examples/p5_demo_manifest.json").read_text(encoding="utf-8"))
    s = d["splits"]
    s["val"][0]["ml_logits"] = [3.0, -3.0]
    s["val"][1]["ml_logits"] = [0.2, 0.0]
    # After temperature scaling, class-1 probability on the clean test row is
    # above the tuned threshold but below qhat, so only class 0 is retained.
    s["test"][0]["ml_logits"] = [0.6, 0.0]
    s["cal"] = [
        dict(
            sample_id=f"c{i}",
            site_id=f"site-cal-{i}",
            timestamp_utc="2026-01-10T08:00:00Z",
            baseline_approved_at_utc="2026-01-09T00:00:00Z",
            dhash=f"{((i + 100) * 0x09172B3D4E5F6173) & ((1 << 64) - 1):016x}",
            label=i % 2,
            baseline_score=float(i % 2),
            ml_logits=[0.4, 0.0] if not i % 2 else [0.0, 0.4],
        )
        for i in range(20)
    ]
    ab = evaluate(tmp_path, d)["modes"]["ml_only"]["abstention_breakdown"]
    assert ab["abstain_count"] == 0
    assert ab["singleton_threshold_disagreement_count"] == 1
    assert ab["overall_conformal_singleton_policy"]["fp"] == 0
    assert ab["overall_with_abstention_as_non_alert"]["fp"] == 1
