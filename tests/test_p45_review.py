"""Independent P4.5 regressions. Run with pytest from the project root.

No remote requests, browser, private files or model weights are required.
The tests use temporary SQLite files, in-memory decisions and local PNGs.
"""

import hashlib
import json
from dataclasses import replace
from unittest.mock import patch

import pytest
from PIL import Image

from web_deface_detect import cli
from web_deface_detect.capture import CaptureResult
from web_deface_detect.compare import DiffMetrics, PageSnapshot
from web_deface_detect.config import (
    AlertsConfig,
    AppConfig,
    SchedulerConfig,
    StorageConfig,
    TargetConfig,
    ThresholdsConfig,
)
from web_deface_detect.decision import DecisionResult, evaluate_diff
from web_deface_detect.engine import MonitorEngine
from web_deface_detect.incidents import process_incident_state
from web_deface_detect.storage import BaselineError, MonitorStore


def step(store, n, verdict, signature="A"):
    high = verdict == "SUSPECTED_DEFACEMENT"
    decision = DecisionResult(
        capture_status="HTTP_5XX" if verdict == "INCONCLUSIVE" else "OK",
        content_verdict=verdict,
        ml_status="DISABLED",
        reason_codes=[verdict],
        scores={},
        thresholds={},
        rules_version="1",
        baseline_id="bl",
        severity="HIGH" if high else "LOW",
        stable_change_signature=signature,
    )
    _, transitions = process_incident_state(
        store=store,
        target_id="portal",
        scan_id=str(n),
        decision=decision,
        evidence_paths={},
        recovery_consecutive_clean=2,
    )
    return [t.action for t in transitions if t.incident["incident_kind"] == "CONTENT"]


@pytest.mark.parametrize("middle", ["CHANGED", "REVIEW", "NEEDS_BASELINE", "INCONCLUSIVE"])
def test_clean_streak_must_be_consecutive_after_restart(tmp_path, middle):
    db = tmp_path / "audit.db"
    with MonitorStore(db) as store:
        assert step(store, 1, "SUSPECTED_DEFACEMENT") == ["OPEN"]
        assert step(store, 2, "UNCHANGED") == []
        assert step(store, 3, middle) == []
    with MonitorStore(db) as store:
        assert step(store, 4, "UNCHANGED") == []
        assert step(store, 5, "UNCHANGED") == ["RECOVERED"]


def test_material_change_at_high_severity_updates_once(tmp_path):
    with MonitorStore(tmp_path / "audit.db") as store:
        assert step(store, 1, "SUSPECTED_DEFACEMENT", "title-A") == ["OPEN"]
        assert step(store, 2, "SUSPECTED_DEFACEMENT", "title-B") == ["UPDATE"]
        assert step(store, 3, "SUSPECTED_DEFACEMENT", "title-B") == []


def test_major_main_content_change_cannot_be_unchanged():
    metrics = DiffMetrics(
        viewport_ssim=1.0,
        below_fold_ssim=1.0,
        phash_distance=0,
        changed_pixel_ratio=0.0,
        below_fold_changed_pixel_ratio=0.0,
        masked_area_ratio=0.0,
        mask_cap_exceeded=False,
        title_changed=False,
        text_similarity=0.99,
        main_text_similarity=0.1,
        dom_similarity=1.0,
    )
    result = evaluate_diff(
        metrics=metrics, thresholds=ThresholdsConfig(), baseline_id="bl", ml_status="DISABLED"
    )
    assert result.content_verdict != "UNCHANGED", result.reason_codes


@pytest.fixture
def rig(tmp_path):
    target = TargetConfig(id="portal", url="https://portal.invalid/", important_link_patterns=("/checkout",))
    cfg = AppConfig(
        targets=(target,),
        alerts=AlertsConfig(console_enabled=False),
        scheduler=SchedulerConfig(max_retries=0),
        storage=StorageConfig(
            data_dir=str(tmp_path),
            db_path=str(tmp_path / "test.db"),
            evidence_dir=str(tmp_path / "evidence"),
            events_jsonl_path=str(tmp_path / "events.jsonl"),
        ),
    )
    snap = PageSnapshot(
        title="Store",
        visible_text="Store checkout",
        main_text="Store checkout",
        dom_signature="html body main a",
        links=("https://portal.invalid/checkout",),
        external_links=(),
        script_srcs=(),
        iframe_srcs=(),
        viewport_height=120,
        full_page_height=240,
    )
    viewport, full = tmp_path / "v.png", tmp_path / "f.png"
    Image.new("RGB", (160, 120), "white").save(viewport)
    Image.new("RGB", (160, 240), "white").save(full)
    cap = CaptureResult(
        capture_status="OK",
        reason_codes=[],
        final_url_redacted=target.url,
        http_status=200,
        redirect_chain_redacted=[],
        duration_ms=1,
        viewport_path=str(viewport),
        full_page_path=str(full),
        snapshot=snap,
        content_sha256=hashlib.sha256(viewport.read_bytes()).hexdigest(),
    )
    with MonitorStore(cfg.storage.db_path) as store:
        engine = MonitorEngine(cfg, store)
        with patch("web_deface_detect.engine.capture_target", return_value=cap):
            draft = engine.capture_baseline_draft(target)
        store.approve_baseline(baseline_id=draft["baseline_id"], approved_by="qa", reason="fixture")
        yield engine, target, cap


def test_important_link_change_requires_review(rig):
    engine, target, cap = rig
    new = replace(cap.snapshot, links=("https://portal.invalid/other",))
    with patch("web_deface_detect.engine.capture_target", return_value=replace(cap, snapshot=new)):
        event = engine.scan_target(target)
    assert event["content_verdict"] in {"REVIEW", "SUSPECTED_DEFACEMENT"}


def test_missing_below_fold_image_is_not_full_match(rig):
    engine, target, cap = rig
    partial = replace(
        cap,
        snapshot=replace(cap.snapshot, full_page_truncated=True),
        full_page_path=None,
        reason_codes=["FULL_PAGE_IMAGE_CAP_EXCEEDED", "FULL_PAGE_TRUNCATED"],
    )
    with patch("web_deface_detect.engine.capture_target", return_value=partial):
        event = engine.scan_target(target)
    assert event["content_verdict"] != "UNCHANGED", event["reason_codes"]


def test_recapture_disagreement_is_not_a_clean_scan(rig, tmp_path):
    engine, target, cap = rig
    other = tmp_path / "other.png"
    Image.new("RGB", (160, 120), "black").save(other)
    changed = replace(
        cap,
        snapshot=replace(cap.snapshot, title="Changed", visible_text="ZZZZZZ", main_text="ZZZZZZ"),
        viewport_path=str(other),
        content_sha256=hashlib.sha256(other.read_bytes()).hexdigest(),
    )
    with patch("web_deface_detect.engine.capture_target", side_effect=[changed, cap]):
        event = engine.scan_target(target)
    assert event["recapture_used"]
    assert event["content_verdict"] != "UNCHANGED", event["reason_codes"]


def test_rollback_cannot_promote_unapproved_draft(rig):
    engine, target, cap = rig
    with patch("web_deface_detect.engine.capture_target", return_value=cap):
        draft = engine.capture_baseline_draft(target)
    with pytest.raises(BaselineError):
        engine.store.rollback_baseline(
            target_id=target.id,
            to_baseline_id=draft["baseline_id"],
            approved_by="qa",
            reason="not an archived version",
        )


def test_scan_storage_error_cannot_silently_consume_open(rig, tmp_path):
    engine, target, cap = rig
    outage = replace(
        cap, capture_status="HTTP_5XX", http_status=503, reason_codes=["HTTP_STATUS_503"], snapshot=None
    )
    with patch("web_deface_detect.engine.capture_target", return_value=outage):
        with patch.object(engine.store, "record_scan", side_effect=OSError("test write failed")):
            try:
                engine.scan_target(target, generate_report_for_actionable=False)
            except OSError:
                pass
        engine.scan_target(target, generate_report_for_actionable=False)
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["incident_action"] for e in events].count("OPEN") == 1


def test_internal_worker_error_must_reach_cli(rig, monkeypatch):
    engine, _, _ = rig
    monkeypatch.setattr(cli, "load_config", lambda path: engine.config)
    with patch.object(MonitorEngine, "scan_target", side_effect=OSError("test write failed")):
        code = cli.main(["scan", "--config", "fixture.yaml", "--once", "--json"])
    assert code not in {0, 10}


def test_full_match_control(rig):
    engine, target, cap = rig
    with patch("web_deface_detect.engine.capture_target", return_value=cap):
        event = engine.scan_target(target)
    assert event["content_verdict"] == "UNCHANGED"


def test_sent_outbox_event_is_not_dispatched_twice(rig):
    from web_deface_detect.alerts import emit_event

    engine, target, cap = rig
    outage = replace(
        cap, capture_status="HTTP_5XX", http_status=503, reason_codes=["HTTP_STATUS_503"], snapshot=None
    )
    with patch("web_deface_detect.engine.capture_target", return_value=outage):
        event = engine.scan_target(target, generate_report_for_actionable=False)
    assert event["incident_action"] == "OPEN"
    alerts = replace(
        engine.config.alerts,
        jsonl_enabled=False,
        webhook=replace(engine.config.alerts.webhook, enabled=True, url="https://receiver.invalid/"),
    )
    with patch("web_deface_detect.alerts.send_webhook_event", return_value=(True, 1, None)) as send:
        for _ in range(2):
            emit_event(
                event=event,
                alerts_config=alerts,
                store=engine.store,
                events_jsonl_path=engine.config.storage.events_jsonl_path,
            )
    assert send.call_count == 1


def test_below_fold_threshold_is_used(rig, tmp_path):
    engine, target, cap = rig
    changed = tmp_path / "changed.png"
    full = Image.new("RGB", (160, 240), "white")
    full.paste((243, 243, 243), (0, 120, 160, 240))
    full.save(changed)
    engine.config = replace(
        engine.config, thresholds=replace(engine.config.thresholds, ssim_below_fold_review_max=0.9999)
    )
    with patch(
        "web_deface_detect.engine.capture_target", return_value=replace(cap, full_page_path=str(changed))
    ):
        event = engine.scan_target(target)
    assert 0.985 < event["scores"]["below_fold_ssim"] < 0.9999
    assert event["scores"]["below_fold_changed_pixel_ratio"] == 0.0
    assert event["content_verdict"] == "REVIEW", event["scores"]
