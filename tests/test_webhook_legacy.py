"""Integration tests for local mock webhook receiver and legacy JSON log converter."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from web_deface_detect.alerts import convert_legacy_json_log, emit_event
from web_deface_detect.config import AlertsConfig, WebhookConfig
from web_deface_detect.storage import MonitorStore


def test_webhook_retry_idempotency_and_failure_isolation(tmp_path: Path, monkeypatch):
    received: list[dict] = []
    attempts = {"count": 0}

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            attempts["count"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received.append(
                {
                    "idempotency_key": self.headers.get("Idempotency-Key"),
                    "signature": self.headers.get("X-Signature-SHA256"),
                    "body": json.loads(raw.decode("utf-8")),
                }
            )
            if attempts["count"] == 1:
                self.send_response(500)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    srv = HTTPServer(("127.0.0.1", 0), Receiver)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("TEST_WH_SECRET", "s3cr3t")
        wh_cfg = WebhookConfig(
            enabled=True,
            url=f"http://127.0.0.1:{srv.server_port}/hook",
            secret_env="TEST_WH_SECRET",
            timeout_sec=2.0,
            max_retries=2,
            backoff_base_sec=0.05,
        )
        alerts_cfg = AlertsConfig(console_enabled=False, jsonl_enabled=True, webhook=wh_cfg)
        jsonl_path = tmp_path / "events.jsonl"
        event = {
            "event_schema_version": "1.0.0",
            "event_id": "evt_1",
            "scan_id": "scn_1",
            "target_id": "site-a",
            "timestamp_utc": "2026-12-20T00:00:00+00:00",
            "capture_status": "OK",
            "content_verdict": "SUSPECTED_DEFACEMENT",
            "ml_status": "DISABLED",
            "reason_codes": ["MULTI_SIGNAL_TAKEOVER_CONFIRMED"],
            "scores": {},
            "baseline_id": "bl_1",
            "incident_id": "inc_1",
            "incident_action": "OPEN",
            "duration_ms": 100,
            "evidence": {},
            "raw_html": "<html>should be stripped</html>",
        }
        with MonitorStore(tmp_path / "wh.db") as store:
            res = emit_event(
                event=event,
                alerts_config=alerts_cfg,
                events_jsonl_path=jsonl_path,
                store=store,
                allow_http_webhook_for_test=True,
            )
        assert res["jsonl"] is True
        assert res["webhook"] == "SENT"
        assert attempts["count"] == 2  # failed 500 once, succeeded on retry
        assert received[0]["idempotency_key"] == received[1]["idempotency_key"]
        assert received[1]["signature"].startswith("sha256=")
        assert "raw_html" not in received[1]["body"]

        # Test failure isolation: dead webhook MUST NOT prevent JSONL recording
        dead_cfg = AlertsConfig(
            console_enabled=False,
            jsonl_enabled=True,
            webhook=WebhookConfig(
                enabled=True,
                url="http://127.0.0.1:1/dead",
                timeout_sec=0.3,
                max_retries=0,
            ),
        )
        res_dead = emit_event(
            event={**event, "event_id": "evt_2"},
            alerts_config=dead_cfg,
            events_jsonl_path=jsonl_path,
            allow_http_webhook_for_test=True,
        )
        assert res_dead["jsonl"] is True
        assert res_dead["webhook"].startswith("FAILED:")
        lines = jsonl_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_legacy_json_migration_preserves_original(tmp_path: Path):
    legacy = tmp_path / "log-deface.json"
    original_content = json.dumps(
        [
            {
                "timestamp": "2025-09-26T02:25:51",
                "url": "https://example.invalid",
                "result": "defaced",
                "confidence": 1.23,
                "screenshot": "1.png",
            }
        ],
        indent=2,
    )
    legacy.write_text(original_content, encoding="utf-8")
    out_jsonl = tmp_path / "migrated.jsonl"
    count = convert_legacy_json_log(legacy, out_jsonl)
    assert count == 1
    assert legacy.read_text(encoding="utf-8") == original_content  # untouched
    rec = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert rec["migrated_from_legacy"] is True
    assert rec["legacy_raw_score_unverified"] == 1.23
    assert "DO NOT treat as calibrated probability" in rec["note"]
