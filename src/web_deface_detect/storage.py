"""Transactional SQLite storage with schema migrations, baseline lifecycle, outbox, and retention."""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .evidence import ensure_dir

SCHEMA_VERSION = 2

MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at_utc TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS baselines (
        baseline_id TEXT PRIMARY KEY,
        target_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('DRAFT','APPROVED','ARCHIVED')),
        render_profile_hash TEXT NOT NULL,
        render_profile_json TEXT NOT NULL,
        capture_status TEXT NOT NULL,
        viewport_path TEXT,
        full_page_path TEXT,
        snapshot_json TEXT NOT NULL,
        content_sha256 TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        approved_by TEXT,
        approved_at_utc TEXT,
        approval_reason TEXT,
        UNIQUE(target_id, version)
    );
    CREATE INDEX IF NOT EXISTS idx_baselines_target_status
        ON baselines(target_id, status, version DESC);

    CREATE TABLE IF NOT EXISTS scans (
        scan_id TEXT PRIMARY KEY,
        target_id TEXT NOT NULL,
        timestamp_utc TEXT NOT NULL,
        url_redacted TEXT NOT NULL,
        capture_status TEXT NOT NULL,
        content_verdict TEXT NOT NULL,
        ml_status TEXT NOT NULL,
        reason_codes_json TEXT NOT NULL,
        scores_json TEXT NOT NULL,
        thresholds_json TEXT NOT NULL,
        baseline_id TEXT,
        incident_id TEXT,
        duration_ms INTEGER NOT NULL,
        evidence_json TEXT NOT NULL,
        event_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_scans_target_ts
        ON scans(target_id, timestamp_utc DESC);

    CREATE TABLE IF NOT EXISTS incidents (
        incident_id TEXT PRIMARY KEY,
        target_id TEXT NOT NULL,
        incident_kind TEXT NOT NULL CHECK(incident_kind IN ('CONTENT','AVAILABILITY','POLICY')),
        dedup_key TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('OPEN','RECOVERED')),
        severity TEXT NOT NULL,
        opened_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL,
        recovered_at_utc TEXT,
        consecutive_clean_count INTEGER NOT NULL DEFAULT 0,
        last_signature TEXT NOT NULL,
        last_reason_codes_json TEXT NOT NULL,
        last_scan_id TEXT,
        evidence_paths_json TEXT NOT NULL,
        open_event_emitted INTEGER NOT NULL DEFAULT 0,
        recovered_event_emitted INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_incidents_dedup
        ON incidents(target_id, incident_kind, dedup_key, status);
    CREATE INDEX IF NOT EXISTS idx_incidents_status
        ON incidents(target_id, status);

    CREATE TABLE IF NOT EXISTS alert_outbox (
        outbox_id TEXT PRIMARY KEY,
        event_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL UNIQUE,
        channel TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('PENDING','SENT','FAILED')),
        attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        created_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL
    );
    """,
}


class BaselineError(ValueError):
    """Raised on invalid baseline approval/rollback transitions."""


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


class MonitorStore:
    """Thread-safe-per-connection SQLite repository with explicit nested-safe transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        ensure_dir(self.db_path.parent)
        self._tx_depth = 0
        # Use explicit transaction control (autocommit / isolation_level=None) so
        # nested helper calls never commit prematurely.
        self._conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=15000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        for attempt in range(5):
            try:
                self._conn.execute("PRAGMA journal_mode=WAL;")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
        self.migrate()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> MonitorStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """Explicit nested-safe IMMEDIATE transaction.

        Only the outermost transaction issues BEGIN/COMMIT/ROLLBACK.
        """
        if self._tx_depth == 0:
            self._conn.execute("BEGIN IMMEDIATE")
        self._tx_depth += 1
        try:
            yield
        except BaseException:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        else:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                self._conn.execute("COMMIT")

    def migrate(self) -> int:
        with self.transaction():
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_utc TEXT NOT NULL
                )
                """
            )
            cur = self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations")
            current = int(cur.fetchone()[0])

            if current < 1:
                for stmt in _split_sql_statements(MIGRATIONS[1]):
                    self._conn.execute(stmt)
                self._conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at_utc) VALUES (1, ?)",
                    (utc_now_iso(),),
                )
                current = 1

            if current < 2:
                self._apply_migration_v2()
                self._conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at_utc) VALUES (2, ?)",
                    (utc_now_iso(),),
                )
                current = 2
        return current

    def _apply_migration_v2(self) -> None:
        """Upgrade v1 schema to v2 safely without losing existing rows."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_events (
                event_id TEXT PRIMARY KEY,
                scan_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                incident_id TEXT,
                incident_kind TEXT,
                incident_action TEXT,
                payload_json TEXT NOT NULL,
                jsonl_emitted INTEGER NOT NULL DEFAULT 0,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_scan_events_scan_id ON scan_events(scan_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_scan_events_pending_jsonl ON scan_events(jsonl_emitted, created_at_utc)"
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS baseline_history (
                history_id TEXT PRIMARY KEY,
                baseline_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                action TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT NOT NULL,
                previous_baseline_id TEXT,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_baseline_history_target ON baseline_history(target_id, created_at_utc DESC)"
        )

        inc_cols = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(incidents)").fetchall()
        }
        if "baseline_id" not in inc_cols:
            self._conn.execute("ALTER TABLE incidents ADD COLUMN baseline_id TEXT")

        # Rebuild alert_outbox to add CLAIMED/DEAD_LETTER states and claim/retry metadata.
        outbox_cols = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(alert_outbox)").fetchall()
        }
        if "claimed_at_utc" not in outbox_cols:
            self._conn.execute(
                """
                CREATE TABLE alert_outbox_v2 (
                    outbox_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    channel TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('PENDING','CLAIMED','SENT','FAILED','DEAD_LETTER')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    final_error_class TEXT,
                    claimed_at_utc TEXT,
                    claimed_by TEXT,
                    next_retry_at_utc TEXT,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                INSERT INTO alert_outbox_v2(
                    outbox_id, event_id, idempotency_key, channel, payload_json,
                    status, attempts, last_error, created_at_utc, updated_at_utc
                )
                SELECT
                    outbox_id, event_id, idempotency_key, channel, payload_json,
                    status, attempts, last_error, created_at_utc, updated_at_utc
                FROM alert_outbox
                """
            )
            self._conn.execute("DROP TABLE alert_outbox")
            self._conn.execute("ALTER TABLE alert_outbox_v2 RENAME TO alert_outbox")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alert_outbox_status ON alert_outbox(status, next_retry_at_utc)"
            )

    def get_schema_version(self) -> int:
        cur = self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations")
        return int(cur.fetchone()[0])

    # ---- Baselines & History ----

    def _record_baseline_history(
        self,
        *,
        baseline_id: str,
        target_id: str,
        action: str,
        actor: str,
        reason: str,
        previous_baseline_id: str | None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO baseline_history(
                history_id, baseline_id, target_id, action, actor, reason,
                previous_baseline_id, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"bh_{uuid.uuid4().hex[:12]}",
                baseline_id,
                target_id,
                action,
                actor,
                reason,
                previous_baseline_id,
                utc_now_iso(),
            ),
        )

    def list_baseline_history(self, target_id: str | None = None) -> list[dict[str, Any]]:
        if target_id:
            rows = self._conn.execute(
                "SELECT * FROM baseline_history WHERE target_id = ? ORDER BY created_at_utc DESC, rowid DESC",
                (target_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM baseline_history ORDER BY created_at_utc DESC, rowid DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def create_baseline_draft(
        self,
        *,
        target_id: str,
        render_profile_hash: str,
        render_profile_dict: dict[str, Any],
        capture_status: str,
        viewport_path: str | None,
        full_page_path: str | None,
        snapshot_dict: dict[str, Any],
        content_sha256: str,
    ) -> dict[str, Any]:
        with self.transaction():
            cur = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM baselines WHERE target_id = ?",
                (target_id,),
            )
            next_version = int(cur.fetchone()[0]) + 1
            baseline_id = f"bl_{uuid.uuid4().hex[:12]}"
            now = utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO baselines(
                    baseline_id, target_id, version, status,
                    render_profile_hash, render_profile_json,
                    capture_status, viewport_path, full_page_path,
                    snapshot_json, content_sha256, created_at_utc
                ) VALUES (?, ?, ?, 'DRAFT', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    baseline_id,
                    target_id,
                    next_version,
                    render_profile_hash,
                    json.dumps(render_profile_dict, sort_keys=True),
                    capture_status,
                    viewport_path,
                    full_page_path,
                    json.dumps(snapshot_dict, ensure_ascii=False),
                    content_sha256,
                    now,
                ),
            )
        return self.get_baseline(baseline_id)  # type: ignore[return-value]

    def get_baseline(self, baseline_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM baselines WHERE baseline_id = ?", (baseline_id,)
        ).fetchone()
        return self._row_to_baseline(row) if row else None

    def get_approved_baseline(self, target_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT * FROM baselines
            WHERE target_id = ? AND status = 'APPROVED'
            ORDER BY version DESC LIMIT 1
            """,
            (target_id,),
        ).fetchone()
        return self._row_to_baseline(row) if row else None

    def list_baselines(self, target_id: str | None = None) -> list[dict[str, Any]]:
        if target_id:
            rows = self._conn.execute(
                "SELECT * FROM baselines WHERE target_id = ? ORDER BY version DESC",
                (target_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM baselines ORDER BY target_id ASC, version DESC"
            ).fetchall()
        return [self._row_to_baseline(r) for r in rows]

    def approve_baseline(
        self,
        *,
        baseline_id: str,
        approved_by: str,
        reason: str,
    ) -> dict[str, Any]:
        if not approved_by or not approved_by.strip():
            raise BaselineError("approver identity is required")
        if not reason or not reason.strip():
            raise BaselineError("approval reason is required")
        with self.transaction():
            row = self._conn.execute(
                "SELECT * FROM baselines WHERE baseline_id = ?", (baseline_id,)
            ).fetchone()
            if not row:
                raise BaselineError(f"Baseline not found: {baseline_id}")
            if row["capture_status"] != "OK":
                raise BaselineError(
                    f"Cannot approve baseline {baseline_id}: capture_status is '{row['capture_status']}' (must be OK)"
                )
            vp = row["viewport_path"]
            if not vp or not Path(vp).exists():
                raise BaselineError(
                    f"Cannot approve baseline {baseline_id}: viewport image missing at {vp}"
                )
            expected_hash = (row["content_sha256"] or "").lower()
            actual_hash = _sha256_file(vp)
            if expected_hash and actual_hash != expected_hash:
                raise BaselineError(
                    f"Cannot approve baseline {baseline_id}: viewport SHA-256 mismatch (expected {expected_hash}, got {actual_hash})"
                )
            target_id = row["target_id"]
            prev = self._conn.execute(
                "SELECT baseline_id FROM baselines WHERE target_id = ? AND status = 'APPROVED' ORDER BY version DESC LIMIT 1",
                (target_id,),
            ).fetchone()
            prev_id = prev["baseline_id"] if prev else None
            self._conn.execute(
                "UPDATE baselines SET status = 'ARCHIVED' WHERE target_id = ? AND status = 'APPROVED'",
                (target_id,),
            )
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE baselines
                SET status = 'APPROVED', approved_by = ?, approved_at_utc = ?, approval_reason = ?
                WHERE baseline_id = ?
                """,
                (approved_by.strip(), now, reason.strip(), baseline_id),
            )
            self._record_baseline_history(
                baseline_id=baseline_id,
                target_id=target_id,
                action="APPROVE",
                actor=approved_by.strip(),
                reason=reason.strip(),
                previous_baseline_id=prev_id,
            )
        return self.get_baseline(baseline_id)  # type: ignore[return-value]

    def rollback_baseline(
        self,
        *,
        target_id: str,
        to_baseline_id: str | None = None,
        approved_by: str,
        reason: str,
    ) -> dict[str, Any]:
        if not approved_by or not approved_by.strip():
            raise BaselineError("approver identity is required for rollback")
        if not reason or not reason.strip():
            raise BaselineError("rollback reason is required")
        with self.transaction():
            if to_baseline_id:
                row = self._conn.execute(
                    "SELECT * FROM baselines WHERE baseline_id = ?",
                    (to_baseline_id,),
                ).fetchone()
                if not row:
                    raise BaselineError(f"Baseline not found: {to_baseline_id}")
                if row["target_id"] != target_id:
                    raise BaselineError(
                        f"Baseline {to_baseline_id} belongs to target '{row['target_id']}', not '{target_id}'"
                    )
                if row["status"] != "ARCHIVED" or not row["approved_at_utc"]:
                    raise BaselineError(
                        f"Cannot rollback to baseline {to_baseline_id}: status is '{row['status']}' (must be previously approved ARCHIVED baseline)"
                    )
            else:
                row = self._conn.execute(
                    """
                    SELECT * FROM baselines
                    WHERE target_id = ? AND status = 'ARCHIVED'
                      AND approved_at_utc IS NOT NULL AND capture_status = 'OK'
                    ORDER BY version DESC LIMIT 1
                    """,
                    (target_id,),
                ).fetchone()
                if not row:
                    raise BaselineError(f"No previously approved ARCHIVED baseline available for rollback on {target_id}")

            if row["capture_status"] != "OK":
                raise BaselineError(
                    f"Cannot rollback to failed baseline {row['baseline_id']} ({row['capture_status']})"
                )
            vp = row["viewport_path"]
            if not vp or not Path(vp).exists():
                raise BaselineError(
                    f"Cannot rollback to baseline {row['baseline_id']}: image file missing"
                )
            expected_hash = (row["content_sha256"] or "").lower()
            actual_hash = _sha256_file(vp)
            if not expected_hash or actual_hash != expected_hash:
                raise BaselineError(
                    f"Cannot rollback to baseline {row['baseline_id']}: viewport SHA-256 mismatch"
                )
            prev = self._conn.execute(
                "SELECT baseline_id FROM baselines WHERE target_id = ? AND status = 'APPROVED' ORDER BY version DESC LIMIT 1",
                (target_id,),
            ).fetchone()
            prev_id = prev["baseline_id"] if prev else None
            self._conn.execute(
                "UPDATE baselines SET status = 'ARCHIVED' WHERE target_id = ? AND status = 'APPROVED'",
                (target_id,),
            )
            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE baselines
                SET status = 'APPROVED', approved_by = ?, approved_at_utc = ?, approval_reason = ?
                WHERE baseline_id = ?
                """,
                (approved_by.strip(), now, f"ROLLBACK: {reason.strip()}", row["baseline_id"]),
            )
            self._record_baseline_history(
                baseline_id=row["baseline_id"],
                target_id=target_id,
                action="ROLLBACK",
                actor=approved_by.strip(),
                reason=reason.strip(),
                previous_baseline_id=prev_id,
            )
            chosen_id = row["baseline_id"]
        return self.get_baseline(chosen_id)  # type: ignore[return-value]

    @staticmethod
    def _row_to_baseline(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "baseline_id": row["baseline_id"],
            "target_id": row["target_id"],
            "version": row["version"],
            "status": row["status"],
            "render_profile_hash": row["render_profile_hash"],
            "render_profile": json.loads(row["render_profile_json"]),
            "capture_status": row["capture_status"],
            "viewport_path": row["viewport_path"],
            "full_page_path": row["full_page_path"],
            "snapshot": json.loads(row["snapshot_json"]),
            "content_sha256": row["content_sha256"],
            "created_at_utc": row["created_at_utc"],
            "approved_by": row["approved_by"],
            "approved_at_utc": row["approved_at_utc"],
            "approval_reason": row["approval_reason"],
        }

    # ---- Scans & Events ----

    def record_scan(self, event: dict[str, Any]) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO scans(
                    scan_id, target_id, timestamp_utc, url_redacted,
                    capture_status, content_verdict, ml_status,
                    reason_codes_json, scores_json, thresholds_json,
                    baseline_id, incident_id, duration_ms,
                    evidence_json, event_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["scan_id"],
                    event["target_id"],
                    event["timestamp_utc"],
                    event.get("url", ""),
                    event["capture_status"],
                    event["content_verdict"],
                    event["ml_status"],
                    json.dumps(event.get("reason_codes") or [], ensure_ascii=False),
                    json.dumps(event.get("scores") or {}, ensure_ascii=False),
                    json.dumps(event.get("thresholds") or {}, ensure_ascii=False),
                    event.get("baseline_id"),
                    event.get("incident_id"),
                    int(event.get("duration_ms", 0)),
                    json.dumps(event.get("evidence") or {}, ensure_ascii=False),
                    json.dumps(event, ensure_ascii=False),
                ),
            )

    def update_scan_evidence(self, scan_id: str, evidence: dict[str, Any]) -> None:
        with self.transaction():
            row = self._conn.execute(
                "SELECT event_json FROM scans WHERE scan_id = ?", (scan_id,)
            ).fetchone()
            if not row:
                return
            ev_obj = json.loads(row["event_json"])
            ev_obj["evidence"] = evidence
            self._conn.execute(
                "UPDATE scans SET evidence_json = ?, event_json = ? WHERE scan_id = ?",
                (
                    json.dumps(evidence, ensure_ascii=False),
                    json.dumps(ev_obj, ensure_ascii=False),
                    scan_id,
                ),
            )

    def list_scans(self, target_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if target_id:
            rows = self._conn.execute(
                "SELECT event_json FROM scans WHERE target_id = ? ORDER BY timestamp_utc DESC, rowid DESC LIMIT ?",
                (target_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT event_json FROM scans ORDER BY timestamp_utc DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r["event_json"]) for r in rows]

    def insert_scan_event(self, event: dict[str, Any], *, jsonl_emitted: bool = False) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT OR IGNORE INTO scan_events(
                    event_id, scan_id, target_id, timestamp_utc,
                    incident_id, incident_kind, incident_action,
                    payload_json, jsonl_emitted, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["scan_id"],
                    event["target_id"],
                    event["timestamp_utc"],
                    event.get("incident_id"),
                    event.get("incident_kind"),
                    event.get("incident_action"),
                    json.dumps(event, ensure_ascii=False),
                    int(bool(jsonl_emitted)),
                    utc_now_iso(),
                ),
            )

    def get_pending_jsonl_events(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT payload_json FROM scan_events
            WHERE jsonl_emitted = 0
            ORDER BY created_at_utc ASC, rowid ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def mark_scan_event_jsonl_emitted(self, event_id: str) -> None:
        with self.transaction():
            self._conn.execute(
                "UPDATE scan_events SET jsonl_emitted = 1 WHERE event_id = ?",
                (event_id,),
            )

    def update_scan_event_payload(self, event_id: str, payload: dict[str, Any]) -> None:
        with self.transaction():
            self._conn.execute(
                "UPDATE scan_events SET payload_json = ? WHERE event_id = ?",
                (json.dumps(payload, ensure_ascii=False), event_id),
            )

    def list_scan_events(self, target_id: str | None = None) -> list[dict[str, Any]]:
        if target_id:
            rows = self._conn.execute(
                "SELECT payload_json FROM scan_events WHERE target_id = ? ORDER BY created_at_utc ASC, rowid ASC",
                (target_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload_json FROM scan_events ORDER BY created_at_utc ASC, rowid ASC"
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    # ---- Incidents ----

    def get_open_incidents(
        self, target_id: str, incident_kind: str | None = None
    ) -> list[dict[str, Any]]:
        if incident_kind:
            rows = self._conn.execute(
                """
                SELECT * FROM incidents
                WHERE target_id = ? AND incident_kind = ? AND status = 'OPEN'
                ORDER BY opened_at_utc DESC
                """,
                (target_id, incident_kind),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM incidents WHERE target_id = ? AND status = 'OPEN' ORDER BY opened_at_utc DESC",
                (target_id,),
            ).fetchall()
        return [self._row_to_incident(r) for r in rows]

    def get_all_incidents(self, target_id: str | None = None) -> list[dict[str, Any]]:
        if target_id:
            rows = self._conn.execute(
                "SELECT * FROM incidents WHERE target_id = ? ORDER BY opened_at_utc DESC",
                (target_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM incidents ORDER BY opened_at_utc DESC"
            ).fetchall()
        return [self._row_to_incident(r) for r in rows]

    def get_incident(self, incident_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
        ).fetchone()
        return self._row_to_incident(row) if row else None

    def insert_incident(self, inc: dict[str, Any]) -> None:
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO incidents(
                    incident_id, target_id, incident_kind, dedup_key, status, severity,
                    opened_at_utc, updated_at_utc, recovered_at_utc,
                    consecutive_clean_count, last_signature, last_reason_codes_json,
                    last_scan_id, evidence_paths_json,
                    open_event_emitted, recovered_event_emitted, baseline_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inc["incident_id"],
                    inc["target_id"],
                    inc["incident_kind"],
                    inc["dedup_key"],
                    inc["status"],
                    inc["severity"],
                    inc["opened_at_utc"],
                    inc["updated_at_utc"],
                    inc.get("recovered_at_utc"),
                    int(inc.get("consecutive_clean_count", 0)),
                    inc["last_signature"],
                    json.dumps(inc.get("last_reason_codes") or [], ensure_ascii=False),
                    inc.get("last_scan_id"),
                    json.dumps(inc.get("evidence_paths") or [], ensure_ascii=False),
                    int(bool(inc.get("open_event_emitted", False))),
                    int(bool(inc.get("recovered_event_emitted", False))),
                    inc.get("baseline_id"),
                ),
            )

    def update_incident(self, inc: dict[str, Any]) -> None:
        with self.transaction():
            self._conn.execute(
                """
                UPDATE incidents SET
                    status = ?, severity = ?, updated_at_utc = ?, recovered_at_utc = ?,
                    consecutive_clean_count = ?, last_signature = ?,
                    last_reason_codes_json = ?, last_scan_id = ?,
                    evidence_paths_json = ?,
                    open_event_emitted = ?, recovered_event_emitted = ?, baseline_id = ?
                WHERE incident_id = ?
                """,
                (
                    inc["status"],
                    inc["severity"],
                    inc["updated_at_utc"],
                    inc.get("recovered_at_utc"),
                    int(inc.get("consecutive_clean_count", 0)),
                    inc["last_signature"],
                    json.dumps(inc.get("last_reason_codes") or [], ensure_ascii=False),
                    inc.get("last_scan_id"),
                    json.dumps(inc.get("evidence_paths") or [], ensure_ascii=False),
                    int(bool(inc.get("open_event_emitted", False))),
                    int(bool(inc.get("recovered_event_emitted", False))),
                    inc.get("baseline_id"),
                    inc["incident_id"],
                ),
            )

    def attach_incident_evidence(self, incident_id: str, paths: list[str]) -> None:
        clean = [p for p in paths if p]
        if not clean:
            return
        with self.transaction():
            row = self._conn.execute(
                "SELECT evidence_paths_json FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
            if not row:
                return
            existing = json.loads(row["evidence_paths_json"])
            merged = list(dict.fromkeys([*existing, *clean]))
            self._conn.execute(
                "UPDATE incidents SET evidence_paths_json = ?, updated_at_utc = ? WHERE incident_id = ?",
                (json.dumps(merged, ensure_ascii=False), utc_now_iso(), incident_id),
            )

    @staticmethod
    def _row_to_incident(row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        return {
            "incident_id": row["incident_id"],
            "target_id": row["target_id"],
            "incident_kind": row["incident_kind"],
            "dedup_key": row["dedup_key"],
            "status": row["status"],
            "severity": row["severity"],
            "opened_at_utc": row["opened_at_utc"],
            "updated_at_utc": row["updated_at_utc"],
            "recovered_at_utc": row["recovered_at_utc"],
            "consecutive_clean_count": row["consecutive_clean_count"],
            "last_signature": row["last_signature"],
            "last_reason_codes": json.loads(row["last_reason_codes_json"]),
            "last_scan_id": row["last_scan_id"],
            "evidence_paths": json.loads(row["evidence_paths_json"]),
            "open_event_emitted": bool(row["open_event_emitted"]),
            "recovered_event_emitted": bool(row["recovered_event_emitted"]),
            "baseline_id": row["baseline_id"] if "baseline_id" in keys else None,
        }

    # ---- Alert Outbox ----

    def enqueue_outbox(
        self,
        *,
        event_id: str,
        idempotency_key: str,
        channel: str,
        payload: dict[str, Any],
    ) -> bool:
        now = utc_now_iso()
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO alert_outbox(
                    outbox_id, event_id, idempotency_key, channel,
                    payload_json, status, attempts, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, 'PENDING', 0, ?, ?)
                """,
                (
                    f"ob_{uuid.uuid4().hex[:12]}",
                    event_id,
                    idempotency_key,
                    channel,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            return cur.rowcount > 0

    def get_outbox_row(self, idempotency_key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM alert_outbox WHERE idempotency_key = ?", (idempotency_key,)
        ).fetchone()
        return dict(row) if row else None

    def claim_outbox(
        self,
        idempotency_key: str,
        *,
        worker_id: str,
        stale_after_sec: int = 60,
    ) -> tuple[bool, str]:
        """Atomically claim an outbox entry so two workers cannot dispatch it concurrently.

        Returns (claimed, current_status).
        """
        now_dt = dt.datetime.now(dt.timezone.utc)
        now = now_dt.replace(microsecond=0).isoformat()
        stale_cutoff = (now_dt - dt.timedelta(seconds=stale_after_sec)).replace(microsecond=0).isoformat()
        with self.transaction():
            row = self._conn.execute(
                "SELECT status, claimed_at_utc FROM alert_outbox WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if not row:
                return False, "MISSING"
            status = str(row["status"])
            if status in {"SENT", "DEAD_LETTER"}:
                return False, status
            if status == "CLAIMED":
                claimed_at = row["claimed_at_utc"] or ""
                if claimed_at >= stale_cutoff:
                    return False, "CLAIMED"
            cur = self._conn.execute(
                """
                UPDATE alert_outbox
                SET status = 'CLAIMED', claimed_by = ?, claimed_at_utc = ?, updated_at_utc = ?
                WHERE idempotency_key = ?
                  AND (status IN ('PENDING', 'FAILED') OR (status = 'CLAIMED' AND COALESCE(claimed_at_utc, '') < ?))
                """,
                (worker_id, now, now, idempotency_key, stale_cutoff),
            )
            if cur.rowcount == 1:
                return True, "CLAIMED"
            row2 = self._conn.execute(
                "SELECT status FROM alert_outbox WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            return False, str(row2["status"]) if row2 else "MISSING"

    def update_outbox_status(
        self,
        idempotency_key: str,
        status: str,
        *,
        attempts: int,
        last_error: str | None = None,
        final_error_class: str | None = None,
        next_retry_at_utc: str | None = None,
    ) -> None:
        with self.transaction():
            self._conn.execute(
                """
                UPDATE alert_outbox
                SET status = ?, attempts = ?, last_error = ?, final_error_class = ?,
                    next_retry_at_utc = ?, claimed_at_utc = NULL, claimed_by = NULL,
                    updated_at_utc = ?
                WHERE idempotency_key = ?
                """,
                (
                    status,
                    attempts,
                    last_error,
                    final_error_class,
                    next_retry_at_utc,
                    utc_now_iso(),
                    idempotency_key,
                ),
            )

    def get_pending_outbox(self, limit: int = 50) -> list[dict[str, Any]]:
        now = utc_now_iso()
        rows = self._conn.execute(
            """
            SELECT * FROM alert_outbox
            WHERE status IN ('PENDING', 'FAILED')
              AND (next_retry_at_utc IS NULL OR next_retry_at_utc <= ?)
            ORDER BY created_at_utc ASC, rowid ASC
            LIMIT ?
            """,
            (now, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---- Retention ----

    def get_protected_paths(self) -> set[Path]:
        """Collect paths that MUST NOT be deleted by retention cleanup."""
        protected: set[Path] = set()
        rows = self._conn.execute(
            "SELECT viewport_path, full_page_path FROM baselines WHERE status = 'APPROVED'"
        ).fetchall()
        for r in rows:
            for col in ("viewport_path", "full_page_path"):
                if r[col]:
                    protected.add(Path(r[col]).resolve())
        inc_rows = self._conn.execute(
            "SELECT evidence_paths_json FROM incidents WHERE status = 'OPEN'"
        ).fetchall()
        for r in inc_rows:
            for p in json.loads(r["evidence_paths_json"]):
                if p:
                    protected.add(Path(p).resolve())
        return protected

    def enforce_retention(
        self,
        evidence_dir: str | Path,
        *,
        retention_days: int = 30,
        max_storage_bytes: int = 2 * 1024 * 1024 * 1024,
        now_ts: float | None = None,
        write_lock: threading.Lock | None = None,
    ) -> dict[str, Any]:
        """Prune old/excess unreferenced evidence files strictly inside evidence_dir.

        Protects: active APPROVED baselines, ALL OPEN incident evidence (including HTML),
        in-flight `.tmp` files, and any file outside evidence_dir.
        """
        ed = Path(evidence_dir).resolve()
        if not ed.exists():
            return {"deleted_files": 0, "freed_bytes": 0, "remaining_bytes": 0, "protected_count": 0}

        ctx = write_lock if write_lock is not None else contextlib.nullcontext()
        with ctx:
            protected = self.get_protected_paths()
            now = now_ts if now_ts is not None else dt.datetime.now(dt.timezone.utc).timestamp()
            cutoff = now - retention_days * 86400

            files: list[tuple[float, int, Path]] = []
            total_bytes = 0
            for p in ed.iterdir():
                if not p.is_file() or p.is_symlink():
                    continue
                if p.name.startswith(".") and p.name.endswith(".tmp"):
                    continue
                rp = p.resolve()
                if not rp.is_relative_to(ed):
                    continue
                st = rp.stat()
                total_bytes += st.st_size
                files.append((st.st_mtime, st.st_size, rp))

            deleted = 0
            freed = 0
            files.sort(key=lambda item: item[0])
            remaining: list[tuple[float, int, Path]] = []
            for mtime, size, rp in files:
                if rp not in protected and mtime < cutoff:
                    rp.unlink(missing_ok=True)
                    deleted += 1
                    freed += size
                    total_bytes -= size
                else:
                    remaining.append((mtime, size, rp))

            for mtime, size, rp in remaining:
                if total_bytes <= max_storage_bytes:
                    break
                if rp not in protected:
                    rp.unlink(missing_ok=True)
                    deleted += 1
                    freed += size
                    total_bytes -= size

            return {
                "deleted_files": deleted,
                "freed_bytes": freed,
                "remaining_bytes": total_bytes,
                "protected_count": len(protected),
            }

    def check_db_size(self, max_db_bytes: int) -> tuple[bool, int]:
        size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return size <= max_db_bytes, size


def _split_sql_statements(script: str) -> list[str]:
    stmts: list[str] = []
    for raw in script.split(";"):
        s = raw.strip()
        if s:
            stmts.append(s)
    return stmts
