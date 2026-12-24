"""Integration tests for SQLite migrations, baselines, incidents, retention, and ENOSPC handling."""

from __future__ import annotations

import errno
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from web_deface_detect.config import ThresholdsConfig
from web_deface_detect.decision import DecisionResult
from web_deface_detect.evidence import StorageWriteError, atomic_write_bytes
from web_deface_detect.incidents import process_incident_state
from web_deface_detect.storage import BaselineError, MonitorStore


def _decision(
    capture_status: str,
    content_verdict: str,
    sig: str | None = None,
    severity: str = "NONE",
    reasons: list[str] | None = None,
) -> DecisionResult:
    return DecisionResult(
        capture_status=capture_status,
        content_verdict=content_verdict,
        ml_status="DISABLED",
        reason_codes=reasons or [content_verdict],
        scores={},
        thresholds={},
        rules_version="1.0.0",
        baseline_id="bl_test",
        severity=severity,
        stable_change_signature=sig,
    )


def test_sqlite_migrations_and_baseline_lifecycle(tmp_path: Path):
    import hashlib

    db = tmp_path / "m.db"
    img1 = tmp_path / "v1.png"
    img1.write_bytes(b"png1")
    sha1 = hashlib.sha256(b"png1").hexdigest()
    img2 = tmp_path / "v2.png"
    img2.write_bytes(b"png2")
    sha2 = hashlib.sha256(b"png2").hexdigest()

    with MonitorStore(db) as store:
        assert store.get_schema_version() == 2

        # Failed draft MUST be rejected from approval
        bad = store.create_baseline_draft(
            target_id="t1",
            render_profile_hash="h1",
            render_profile_dict={"w": 1280},
            capture_status="HTTP_5XX",
            viewport_path=str(img1),
            full_page_path=None,
            snapshot_dict={},
            content_sha256=sha1,
        )
        with pytest.raises(BaselineError):
            store.approve_baseline(
                baseline_id=bad["baseline_id"], approved_by="alice", reason="force"
            )

        # Missing image draft MUST be rejected
        missing_img = store.create_baseline_draft(
            target_id="t1",
            render_profile_hash="h1",
            render_profile_dict={"w": 1280},
            capture_status="OK",
            viewport_path=str(tmp_path / "missing.png"),
            full_page_path=None,
            snapshot_dict={},
            content_sha256=sha1,
        )
        with pytest.raises(BaselineError):
            store.approve_baseline(
                baseline_id=missing_img["baseline_id"], approved_by="alice", reason="force"
            )

        d1 = store.create_baseline_draft(
            target_id="t1",
            render_profile_hash="h1",
            render_profile_dict={"w": 1280},
            capture_status="OK",
            viewport_path=str(img1),
            full_page_path=None,
            snapshot_dict={"title": "v1"},
            content_sha256=sha1,
        )
        a1 = store.approve_baseline(
            baseline_id=d1["baseline_id"], approved_by="alice", reason="initial"
        )
        assert a1["status"] == "APPROVED"

        d2 = store.create_baseline_draft(
            target_id="t1",
            render_profile_hash="h1",
            render_profile_dict={"w": 1280},
            capture_status="OK",
            viewport_path=str(img2),
            full_page_path=None,
            snapshot_dict={"title": "v2"},
            content_sha256=sha2,
        )
        a2 = store.approve_baseline(
            baseline_id=d2["baseline_id"], approved_by="bob", reason="update"
        )
        assert a2["status"] == "APPROVED"
        assert store.get_baseline(a1["baseline_id"])["status"] == "ARCHIVED"

        rolled = store.rollback_baseline(
            target_id="t1", approved_by="bob", reason="revert bad release"
        )
        assert rolled["baseline_id"] == a1["baseline_id"]
        assert rolled["status"] == "APPROVED"


def test_incident_dedup_restart_and_two_clean_recovery(tmp_path: Path):
    db = tmp_path / "inc.db"
    th = ThresholdsConfig(recovery_consecutive_clean=2)
    defaced = _decision(
        "OK", "SUSPECTED_DEFACEMENT", sig="sig_def_1", severity="HIGH"
    )
    outage = _decision("HTTP_5XX", "INCONCLUSIVE", sig="sig_503", severity="MEDIUM")
    clean = _decision("OK", "UNCHANGED")

    with MonitorStore(db) as store:
        id1, tr1 = process_incident_state(
            store=store, target_id="a", scan_id="s1", decision=defaced, evidence_paths={"diff": "d1.png"}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert [t.action for t in tr1] == ["OPEN"]

        # Repeat -> zero extra OPEN
        id2, tr2 = process_incident_state(
            store=store, target_id="a", scan_id="s2", decision=defaced, evidence_paths={"diff": "d2.png"}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert id2 == id1 and tr2 == []

    # Simulate process restart with brand-new MonitorStore handle
    with MonitorStore(db) as store:
        id3, tr3 = process_incident_state(
            store=store, target_id="a", scan_id="s3", decision=defaced, evidence_paths={}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert id3 == id1 and tr3 == []

        # 503 outage opens separate AVAILABILITY incident and keeps CONTENT open
        avail_id, tr4 = process_incident_state(
            store=store, target_id="a", scan_id="s4", decision=outage, evidence_paths={}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert avail_id != id1
        assert len(tr4) == 1 and tr4[0].incident["incident_kind"] == "AVAILABILITY"
        assert len(store.get_open_incidents("a", "CONTENT")) == 1

        # 1st clean scan -> still OPEN
        _, tr5 = process_incident_state(
            store=store, target_id="a", scan_id="s5", decision=clean, evidence_paths={}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert tr5 == []
        assert len(store.get_open_incidents("a", "CONTENT")) == 1

        # Interruption with 503 resets clean streak
        process_incident_state(
            store=store, target_id="a", scan_id="s6", decision=outage, evidence_paths={}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert store.get_incident(id1)["consecutive_clean_count"] == 0

        # 1st clean scan again -> still OPEN
        _, tr7 = process_incident_state(
            store=store, target_id="a", scan_id="s7", decision=clean, evidence_paths={}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert tr7 == []

        # 2nd consecutive clean scan -> emits RECOVERED once
        _, tr8 = process_incident_state(
            store=store, target_id="a", scan_id="s8", decision=clean, evidence_paths={}, recovery_consecutive_clean=th.recovery_consecutive_clean
        )
        assert sum(1 for t in tr8 if t.action == "RECOVERED" and t.incident["incident_kind"] == "CONTENT") == 1
        assert len(store.get_open_incidents("a", "CONTENT")) == 0


def test_retention_protects_active_baseline_and_open_incident(tmp_path: Path):
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir()
    bl_file = ev_dir / "baseline.png"
    inc_file = ev_dir / "incident.png"
    old_file = ev_dir / "old_junk.png"
    bl_file.write_bytes(b"B" * 100)
    inc_file.write_bytes(b"I" * 100)
    old_file.write_bytes(b"O" * 100)

    old_ts = time.time() - 90 * 86400
    for f in (bl_file, inc_file, old_file):
        os.utime(f, (old_ts, old_ts))

    with MonitorStore(tmp_path / "ret.db") as store:
        import hashlib

        d = store.create_baseline_draft(
            target_id="t",
            render_profile_hash="h",
            render_profile_dict={},
            capture_status="OK",
            viewport_path=str(bl_file),
            full_page_path=None,
            snapshot_dict={},
            content_sha256=hashlib.sha256(bl_file.read_bytes()).hexdigest(),
        )
        store.approve_baseline(baseline_id=d["baseline_id"], approved_by="op", reason="ok")
        store.insert_incident(
            {
                "incident_id": "inc_1",
                "target_id": "t",
                "incident_kind": "CONTENT",
                "dedup_key": "k",
                "status": "OPEN",
                "severity": "HIGH",
                "opened_at_utc": "2026-01-01T00:00:00+00:00",
                "updated_at_utc": "2026-01-01T00:00:00+00:00",
                "consecutive_clean_count": 0,
                "last_signature": "s",
                "last_reason_codes": [],
                "evidence_paths": [str(inc_file)],
                "open_event_emitted": True,
                "recovered_event_emitted": False,
            }
        )
        summary = store.enforce_retention(ev_dir, retention_days=30, max_storage_bytes=1024)
        assert summary["deleted_files"] == 1
        assert bl_file.exists()
        assert inc_file.exists()
        assert not old_file.exists()


def test_enospc_error_surfaces_explicitly(tmp_path: Path):
    dest = tmp_path / "out.bin"
    with patch("builtins.open", side_effect=OSError(errno.ENOSPC, "No space left on device")):
        with pytest.raises(StorageWriteError, match="Disk full"):
            atomic_write_bytes(dest, b"payload")
