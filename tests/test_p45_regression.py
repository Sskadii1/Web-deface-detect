"""Comprehensive P4.5 regression tests covering transactions, outbox, retention, migration, and edge cases."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from web_deface_detect import cli
from web_deface_detect.alerts import (
    dispatch_outbox_item,
    flush_pending_events,
    rotate_jsonl_if_needed,
)
from web_deface_detect.capture import CaptureResult
from web_deface_detect.compare import PageSnapshot
from web_deface_detect.config import (
    AlertsConfig,
    AppConfig,
    SchedulerConfig,
    StorageConfig,
    TargetConfig,
    ThresholdsConfig,
    WebhookConfig,
    parse_config_dict,
)
from web_deface_detect.decision import DecisionResult
from web_deface_detect.engine import MonitorEngine
from web_deface_detect.incidents import process_incident_state
from web_deface_detect.scheduler import WatchScheduler
from web_deface_detect.storage import BaselineError, MonitorStore


def _make_rig(tmp_path: Path, *, webhook_enabled: bool = False):
    target = TargetConfig(
        id="portal",
        url="https://portal.invalid/",
        important_link_patterns=("/checkout",),
    )
    cfg = AppConfig(
        targets=(target,),
        alerts=AlertsConfig(
            console_enabled=False,
            jsonl_enabled=True,
            webhook=WebhookConfig(
                enabled=webhook_enabled,
                url="https://hook.invalid/alert" if webhook_enabled else None,
                max_retries=1,
                backoff_base_sec=0.01,
            ),
        ),
        scheduler=SchedulerConfig(max_retries=0),
        storage=StorageConfig(
            data_dir=str(tmp_path),
            db_path=str(tmp_path / "monitor.db"),
            evidence_dir=str(tmp_path / "evidence"),
            events_jsonl_path=str(tmp_path / "events.jsonl"),
        ),
        thresholds=ThresholdsConfig(recovery_consecutive_clean=2, recapture_confirm=True),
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
    vp, full = tmp_path / "v.png", tmp_path / "f.png"
    Image.new("RGB", (160, 120), "white").save(vp)
    Image.new("RGB", (160, 240), "white").save(full)
    cap = CaptureResult(
        capture_status="OK",
        reason_codes=[],
        final_url_redacted=target.url,
        http_status=200,
        redirect_chain_redacted=[],
        duration_ms=1,
        viewport_path=str(vp),
        full_page_path=str(full),
        snapshot=snap,
        content_sha256=hashlib.sha256(vp.read_bytes()).hexdigest(),
    )
    return cfg, target, cap


def test_post_commit_jsonl_and_html_failure_replay_after_restart(tmp_path: Path):
    cfg, target, cap = _make_rig(tmp_path)
    with MonitorStore(cfg.storage.db_path) as store:
        eng = MonitorEngine(cfg, store)
        with patch("web_deface_detect.engine.capture_target", return_value=cap):
            draft = eng.capture_baseline_draft(target)
        store.approve_baseline(baseline_id=draft["baseline_id"], approved_by="op", reason="init")

        outage = replace(
            cap,
            capture_status="HTTP_5XX",
            http_status=503,
            reason_codes=["HTTP_STATUS_503"],
            snapshot=None,
        )
        # Fail JSONL write AND HTML render AFTER DB commit
        with (
            patch("web_deface_detect.engine.capture_target", return_value=outage),
            patch("web_deface_detect.alerts.append_jsonl_line", side_effect=OSError("jsonl disk full")),
            patch("web_deface_detect.engine.render_html_report", side_effect=OSError("html error")),
        ):
            ev1 = eng.scan_target(target)
        assert ev1["incident_action"] == "OPEN"
        assert len(store.get_pending_jsonl_events()) == 1

    # Reopen DB after restart and replay pending JSONL events
    with MonitorStore(cfg.storage.db_path) as store:
        stats = flush_pending_events(
            store=store,
            alerts_config=cfg.alerts,
            events_jsonl_path=cfg.storage.events_jsonl_path,
        )
        assert stats["jsonl_replayed"] == 1
        assert len(store.get_pending_jsonl_events()) == 0
    lines = [
        json.loads(ln)
        for ln in Path(cfg.storage.events_jsonl_path).read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 1 and lines[0]["incident_action"] == "OPEN"
    assert lines[0]["event_id"] == ev1["event_id"]


def test_both_content_and_availability_recover_same_scan_with_valid_ids(tmp_path: Path):
    cfg, target, cap = _make_rig(tmp_path)
    defaced_vp = tmp_path / "def.png"
    Image.new("RGB", (160, 120), "black").save(defaced_vp)
    defaced_cap = replace(
        cap,
        viewport_path=str(defaced_vp),
        content_sha256=hashlib.sha256(defaced_vp.read_bytes()).hexdigest(),
        snapshot=replace(cap.snapshot, title="HACKED", visible_text="OWNED XXX", main_text="OWNED XXX"),
    )
    outage_cap = replace(
        cap, capture_status="HTTP_5XX", http_status=503, reason_codes=["HTTP_STATUS_503"], snapshot=None
    )

    with MonitorStore(cfg.storage.db_path) as store:
        eng = MonitorEngine(cfg, store)
        with patch("web_deface_detect.engine.capture_target", return_value=cap):
            draft = eng.capture_baseline_draft(target)
        store.approve_baseline(baseline_id=draft["baseline_id"], approved_by="op", reason="init")

        with patch("web_deface_detect.engine.capture_target", side_effect=[defaced_cap, defaced_cap]):
            ev_open_c = eng.scan_target(target, generate_report_for_actionable=False)
        with patch("web_deface_detect.engine.capture_target", return_value=outage_cap):
            ev_open_a = eng.scan_target(target, generate_report_for_actionable=False)
        assert ev_open_c["incident_id"] != ev_open_a["incident_id"]

        # Two consecutive clean scans recover BOTH incidents on the 2nd scan
        with patch("web_deface_detect.engine.capture_target", return_value=cap):
            eng.scan_target(target, generate_report_for_actionable=False)
            ev_rec = eng.scan_target(target, generate_report_for_actionable=False)

        assert ev_rec["incident_id"] is not None  # Never null on RECOVERED!
        scan_row = store.list_scans(target.id, limit=1)[0]
        assert scan_row["incident_id"] is not None
        assert scan_row["incident_action"] == "RECOVERED"

        all_ev = store.list_scan_events(target.id)
        rec_events = [e for e in all_ev if e.get("incident_action") == "RECOVERED"]
        assert len(rec_events) == 2
        assert len({e["event_id"] for e in rec_events}) == 2
        assert {e["incident_kind"] for e in rec_events} == {"CONTENT", "AVAILABILITY"}
        assert all(e["incident_id"] is not None for e in rec_events)


def test_outbox_claim_lock_and_dead_letter_classification(tmp_path: Path):
    cfg, _, _ = _make_rig(tmp_path, webhook_enabled=True)
    with MonitorStore(cfg.storage.db_path) as store:
        key = "inc_1:OPEN:evt_1"
        payload = {"event_id": "evt_1", "incident_id": "inc_1", "incident_action": "OPEN"}
        store.enqueue_outbox(event_id="evt_1", idempotency_key=key, channel="webhook", payload=payload)

        # Worker A claims -> Worker B cannot claim concurrently
        ok_a, st_a = store.claim_outbox(key, worker_id="worker-a")
        ok_b, st_b = store.claim_outbox(key, worker_id="worker-b")
        assert ok_a is True and st_a == "CLAIMED"
        assert ok_b is False and st_b == "CLAIMED"

        # Reset to PENDING, then test permanent 400 -> DEAD_LETTER (no infinite retry)
        store.update_outbox_status(key, "PENDING", attempts=0)
        with patch("web_deface_detect.alerts.send_webhook_event", return_value=(False, 1, "HTTP 400")):
            res = dispatch_outbox_item(
                store=store,
                idempotency_key=key,
                payload=payload,
                webhook_config=cfg.alerts.webhook,
            )
        assert res.startswith("DEAD_LETTER:")
        assert store.get_outbox_row(key)["final_error_class"] == "PERMANENT_HTTP_400"

        # Subsequent call MUST skip DEAD_LETTER
        with patch("web_deface_detect.alerts.send_webhook_event") as mock_send:
            res2 = dispatch_outbox_item(
                store=store,
                idempotency_key=key,
                payload=payload,
                webhook_config=cfg.alerts.webhook,
            )
        assert res2 == "SKIPPED:DEAD_LETTER"
        assert mock_send.call_count == 0


def test_rollback_rejects_wrong_target_missing_actor_bad_hash_and_logs_history(tmp_path: Path):
    img1 = tmp_path / "b1.png"
    img1.write_bytes(b"img1")
    h1 = hashlib.sha256(b"img1").hexdigest()
    img2 = tmp_path / "b2.png"
    img2.write_bytes(b"img2")
    h2 = hashlib.sha256(b"img2").hexdigest()

    with MonitorStore(tmp_path / "rb.db") as store:
        d1 = store.create_baseline_draft(
            target_id="t1", render_profile_hash="p", render_profile_dict={},
            capture_status="OK", viewport_path=str(img1), full_page_path=None,
            snapshot_dict={}, content_sha256=h1,
        )
        store.approve_baseline(baseline_id=d1["baseline_id"], approved_by="alice", reason="v1")
        d2 = store.create_baseline_draft(
            target_id="t1", render_profile_hash="p", render_profile_dict={},
            capture_status="OK", viewport_path=str(img2), full_page_path=None,
            snapshot_dict={}, content_sha256=h2,
        )
        store.approve_baseline(baseline_id=d2["baseline_id"], approved_by="alice", reason="v2")

        # Wrong target
        with pytest.raises(BaselineError, match="belongs to target"):
            store.rollback_baseline(target_id="other", to_baseline_id=d1["baseline_id"], approved_by="bob", reason="x")
        # Missing approver/reason
        with pytest.raises(BaselineError):
            store.rollback_baseline(target_id="t1", to_baseline_id=d1["baseline_id"], approved_by=" ", reason="x")
        with pytest.raises(BaselineError):
            store.rollback_baseline(target_id="t1", to_baseline_id=d1["baseline_id"], approved_by="bob", reason="")
        # Hash mismatch
        img1.write_bytes(b"TAMPERED")
        with pytest.raises(BaselineError, match="SHA-256 mismatch"):
            store.rollback_baseline(target_id="t1", to_baseline_id=d1["baseline_id"], approved_by="bob", reason="r")
        # Restore real bytes and rollback cleanly
        img1.write_bytes(b"img1")
        rb = store.rollback_baseline(target_id="t1", to_baseline_id=d1["baseline_id"], approved_by="bob", reason="revert")
        assert rb["baseline_id"] == d1["baseline_id"]
        hist = store.list_baseline_history("t1")
        assert [h["action"] for h in hist] == ["ROLLBACK", "APPROVE", "APPROVE"]


def test_v1_to_v2_migration_preserves_existing_rows(tmp_path: Path):
    db = tmp_path / "v1.db"
    # Create a real v1 schema database
    from web_deface_detect.storage import MIGRATIONS, _split_sql_statements

    con = sqlite3.connect(str(db))
    for stmt in _split_sql_statements(MIGRATIONS[1]):
        con.execute(stmt)
    con.execute("INSERT INTO schema_migrations(version, applied_at_utc) VALUES (1, '2026-01-01T00:00:00+00:00')")
    con.execute(
        """
        INSERT INTO alert_outbox(outbox_id, event_id, idempotency_key, channel, payload_json, status, attempts, created_at_utc, updated_at_utc)
        VALUES ('ob_1', 'evt_1', 'k1', 'webhook', '{}', 'SENT', 1, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')
        """
    )
    con.commit()
    con.close()

    with MonitorStore(db) as store:
        assert store.get_schema_version() == 2
        row = store.get_outbox_row("k1")
        assert row is not None and row["status"] == "SENT" and row["attempts"] == 1


def test_recapture_failure_preserves_both_attempts_and_statuses(tmp_path: Path):
    cfg, target, cap = _make_rig(tmp_path)
    defaced_vp = tmp_path / "def2.png"
    Image.new("RGB", (160, 120), "black").save(defaced_vp)
    defaced_cap = replace(
        cap,
        http_status=200,
        viewport_path=str(defaced_vp),
        content_sha256=hashlib.sha256(defaced_vp.read_bytes()).hexdigest(),
        snapshot=replace(cap.snapshot, title="OWNED", visible_text="HACKED BY X", main_text="HACKED BY X"),
    )
    fail_cap = replace(cap, capture_status="HTTP_5XX", http_status=503, reason_codes=["HTTP_STATUS_503"], snapshot=None)

    with MonitorStore(cfg.storage.db_path) as store:
        eng = MonitorEngine(cfg, store)
        with patch("web_deface_detect.engine.capture_target", return_value=cap):
            draft = eng.capture_baseline_draft(target)
        store.approve_baseline(baseline_id=draft["baseline_id"], approved_by="op", reason="init")
        with patch("web_deface_detect.engine.capture_target", side_effect=[defaced_cap, fail_cap]):
            ev = eng.scan_target(target, generate_report_for_actionable=False)

    assert ev["content_verdict"] == "INCONCLUSIVE"
    assert "RECAPTURE_FAILED" in ev["reason_codes"]
    assert ev["evidence"]["diff_image"] and Path(ev["evidence"]["diff_image"]).exists()
    obs = ev["observations"]
    assert len(obs) == 2
    assert obs[0]["role"] == "initial" and obs[0]["http_status"] == 200
    assert obs[1]["role"] == "recapture" and obs[1]["http_status"] == 503
    assert obs[0]["observation_id"] != obs[1]["observation_id"]


def test_watch_empty_targets_and_retention_protects_html_tmp_outside(tmp_path: Path):
    cfg, _, _ = _make_rig(tmp_path)
    # Empty target list must return immediately without hanging
    sched = WatchScheduler(cfg, target_ids=set())
    assert sched.run_forever(max_cycles=5) == 0

    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir(parents=True)
    html_open = ev_dir / "open_report.html"
    tmp_file = ev_dir / ".inflight.tmp"
    expired = ev_dir / "expired.png"
    outside = tmp_path / "outside.png"
    for f in (html_open, tmp_file, expired, outside):
        f.write_bytes(b"data")
        old_ts = time.time() - 90 * 86400
        os.utime(f, (old_ts, old_ts))

    with MonitorStore(cfg.storage.db_path) as store:
        dec = DecisionResult(
            capture_status="OK", content_verdict="SUSPECTED_DEFACEMENT", ml_status="DISABLED",
            reason_codes=["X"], scores={}, thresholds={}, rules_version="1.0.0",
            baseline_id="bl_1", severity="HIGH", stable_change_signature="sig1",
        )
        inc_id, _ = process_incident_state(
            store=store, target_id="portal", scan_id="s1", decision=dec,
            evidence_paths={"html_report": str(html_open)},
        )
        assert inc_id is not None
        res = store.enforce_retention(ev_dir, retention_days=30, max_storage_bytes=1024 * 1024)
        assert res["deleted_files"] == 1
        assert html_open.exists()
        assert tmp_file.exists()
        assert outside.exists()
        assert not expired.exists()


def test_jsonl_rotation_and_data_dir_env(tmp_path: Path, monkeypatch):
    jp = tmp_path / "events.jsonl"
    jp.write_text("x" * 2048, encoding="utf-8")
    assert rotate_jsonl_if_needed(jp, 1024) is True
    assert not jp.exists()
    assert (tmp_path / "events.jsonl.1").exists()

    monkeypatch.setenv("WEB_DEFACE_DATA_DIR", str(tmp_path / "mounted_data"))
    parsed = parse_config_dict({"targets": [{"id": "t", "url": "https://example.org/"}]})
    assert Path(parsed.storage.data_dir).name == "mounted_data"
    assert Path(parsed.storage.db_path).parent == Path(parsed.storage.data_dir)


@pytest.mark.e2e
def test_doctor_check_browser_launches_sandboxed_chromium(capsys):
    code = cli.main(["doctor", "--check-browser", "--json"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["browser_launch_ok"] is True
    assert out["browser_version"]
