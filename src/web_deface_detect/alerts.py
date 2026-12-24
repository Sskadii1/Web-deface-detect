"""Alerting pipeline: console, rotating JSONL with replay, outbox webhook, legacy log converter."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import random
import ssl
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .config import AlertsConfig, WebhookConfig
from .evidence import append_jsonl_line, atomic_write_text
from .storage import MonitorStore


def build_idempotency_key(event: dict[str, Any]) -> str:
    return f"{event.get('incident_id')}:{event.get('incident_action')}:{event.get('event_id')}"


def rotate_jsonl_if_needed(events_jsonl_path: str | Path, max_bytes: int) -> bool:
    p = Path(events_jsonl_path)
    if max_bytes <= 0 or not p.exists():
        return False
    if p.stat().st_size < max_bytes:
        return False
    backup = p.with_suffix(p.suffix + ".1")
    os.replace(p, backup)
    return True


def _classify_webhook_error(err: str | None) -> tuple[str, bool]:
    """Return (error_class, is_permanent)."""
    if not err:
        return "NONE", False
    if err.startswith("HTTP "):
        try:
            code = int(err.split()[1])
        except (IndexError, ValueError):
            return "HTTP_ERROR", False
        if 400 <= code < 500 and code not in {408, 429}:
            return f"PERMANENT_HTTP_{code}", True
        return f"TRANSIENT_HTTP_{code}", False
    if err in {"WEBHOOK_URL_MISSING", "WEBHOOK_HTTPS_REQUIRED"}:
        return err, True
    return "TRANSIENT_NETWORK_ERROR", False


def send_webhook_event(
    *,
    config: WebhookConfig,
    payload: dict[str, Any],
    idempotency_key: str,
    ssl_context: ssl.SSLContext | None = None,
    allow_http_for_test: bool = False,
) -> tuple[bool, int, str | None]:
    """Send alert JSON (no images, no raw HTML) to approved webhook endpoint.

    Returns (success, attempts_made, last_error).
    """
    if not config.url:
        return False, 0, "WEBHOOK_URL_MISSING"
    if not allow_http_for_test and not config.url.startswith("https://"):
        return False, 0, "WEBHOOK_HTTPS_REQUIRED"

    safe_payload = {
        k: v
        for k, v in payload.items()
        if k not in {"raw_html", "html", "screenshot_bytes", "image_base64"}
    }
    body = json.dumps(safe_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Idempotency-Key": idempotency_key,
        "User-Agent": "web-deface-detect/2.0",
    }
    secret = os.environ.get(config.secret_env)
    if secret:
        sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        headers["X-Signature-SHA256"] = f"sha256={sig}"

    ctx = ssl_context
    if ctx is None and config.url.startswith("https://"):
        ctx = ssl.create_default_context()

    last_err: str | None = None
    attempts = 0
    max_attempts = max(1, config.max_retries + 1)
    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        req = urllib.request.Request(config.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=config.timeout_sec, context=ctx) as resp:
                status = getattr(resp, "status", 200)
                if 200 <= status < 300:
                    return True, attempts, None
                last_err = f"HTTP {status}"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
            if 400 <= exc.code < 500 and exc.code not in {408, 429}:
                break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

        if attempt < max_attempts:
            delay = config.backoff_base_sec * (2 ** (attempt - 1))
            delay += random.uniform(0.0, delay * 0.2)
            time.sleep(min(delay, 5.0))

    return False, attempts, last_err


def _format_console_line(event: dict[str, Any]) -> str:
    action = event.get("incident_action") or "-"
    return (
        f"[{event['timestamp_utc']}] target={event['target_id']} "
        f"capture={event['capture_status']} verdict={event['content_verdict']} "
        f"ml={event['ml_status']} incident={event.get('incident_id') or '-'} "
        f"action={action} reasons={','.join(event.get('reason_codes') or [])}"
    )


def dispatch_outbox_item(
    *,
    store: MonitorStore,
    idempotency_key: str,
    payload: dict[str, Any],
    webhook_config: WebhookConfig,
    worker_id: str | None = None,
    ssl_context: ssl.SSLContext | None = None,
    allow_http_for_test: bool = False,
    max_total_attempts: int = 5,
) -> str:
    """Atomically claim and dispatch one webhook outbox item.

    Never re-dispatches an item already marked SENT or DEAD_LETTER, and avoids
    concurrent double-claim by two workers.
    """
    wid = worker_id or f"wrk_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    claimed, current_status = store.claim_outbox(idempotency_key, worker_id=wid)
    if not claimed:
        return f"SKIPPED:{current_status}"

    row = store.get_outbox_row(idempotency_key)
    prior_attempts = int(row["attempts"]) if row else 0
    ok, attempts_made, err = send_webhook_event(
        config=webhook_config,
        payload=payload,
        idempotency_key=idempotency_key,
        ssl_context=ssl_context,
        allow_http_for_test=allow_http_for_test,
    )
    total_attempts = prior_attempts + attempts_made
    if ok:
        store.update_outbox_status(
            idempotency_key,
            "SENT",
            attempts=total_attempts,
            last_error=None,
            final_error_class="NONE",
            next_retry_at_utc=None,
        )
        return "SENT"

    err_class, is_permanent = _classify_webhook_error(err)
    if is_permanent or total_attempts >= max_total_attempts:
        store.update_outbox_status(
            idempotency_key,
            "DEAD_LETTER",
            attempts=total_attempts,
            last_error=err,
            final_error_class=err_class,
            next_retry_at_utc=None,
        )
        return f"DEAD_LETTER:{err}"

    next_delay_sec = min(300, int(webhook_config.backoff_base_sec * (2 ** min(total_attempts, 6))) + 1)
    next_retry = (
        dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=next_delay_sec)
    ).replace(microsecond=0).isoformat()
    store.update_outbox_status(
        idempotency_key,
        "FAILED",
        attempts=total_attempts,
        last_error=err,
        final_error_class=err_class,
        next_retry_at_utc=next_retry,
    )
    return f"FAILED:{err}"


def flush_pending_events(
    *,
    store: MonitorStore,
    alerts_config: AlertsConfig,
    events_jsonl_path: str | Path,
    max_jsonl_bytes: int = 0,
    ssl_context: ssl.SSLContext | None = None,
    allow_http_webhook_for_test: bool = False,
) -> dict[str, int]:
    """Replay uncommitted-to-JSONL events and pending webhook outbox items after restart."""
    stats = {"jsonl_replayed": 0, "webhook_dispatched": 0, "webhook_failed": 0}

    if alerts_config.jsonl_enabled:
        for ev in store.get_pending_jsonl_events():
            try:
                if max_jsonl_bytes > 0:
                    rotate_jsonl_if_needed(events_jsonl_path, max_jsonl_bytes)
                append_jsonl_line(events_jsonl_path, ev)
                store.mark_scan_event_jsonl_emitted(ev["event_id"])
                stats["jsonl_replayed"] += 1
            except Exception:
                # Preserve pending flag so next run replays safely.
                break

    if alerts_config.webhook.enabled:
        for row in store.get_pending_outbox():
            payload = json.loads(row["payload_json"])
            res = dispatch_outbox_item(
                store=store,
                idempotency_key=row["idempotency_key"],
                payload=payload,
                webhook_config=alerts_config.webhook,
                ssl_context=ssl_context,
                allow_http_for_test=allow_http_webhook_for_test,
            )
            if res == "SENT":
                stats["webhook_dispatched"] += 1
            elif res.startswith(("FAILED:", "DEAD_LETTER:")):
                stats["webhook_failed"] += 1

    return stats


def emit_event(
    *,
    event: dict[str, Any],
    alerts_config: AlertsConfig,
    events_jsonl_path: str | Path,
    store: MonitorStore | None = None,
    console_stream: Any = None,
    webhook_ssl_context: ssl.SSLContext | None = None,
    allow_http_webhook_for_test: bool = False,
    max_jsonl_bytes: int = 0,
) -> dict[str, Any]:
    """Dispatch a committed scan/incident event to console, JSONL, and webhook outbox.

    Guarantees:
    - If store is provided, webhook entries already marked SENT/DEAD_LETTER/CLAIMED
      are NEVER dispatched a second time.
    - Webhook/JSONL failures do NOT roll back committed DB state; pending items remain
      replayable via flush_pending_events().
    """
    results: dict[str, Any] = {"jsonl": False, "console": False, "webhook": "DISABLED"}

    if alerts_config.jsonl_enabled:
        try:
            if max_jsonl_bytes > 0:
                rotate_jsonl_if_needed(events_jsonl_path, max_jsonl_bytes)
            append_jsonl_line(events_jsonl_path, event)
            if store is not None:
                store.mark_scan_event_jsonl_emitted(event["event_id"])
            results["jsonl"] = True
        except Exception as exc:
            results["jsonl"] = f"FAILED:{exc}"

    if alerts_config.console_enabled:
        print(_format_console_line(event), file=console_stream)
        results["console"] = True

    wh = alerts_config.webhook
    if wh.enabled and event.get("incident_action") in {"OPEN", "UPDATE", "RECOVERED"}:
        idem_key = build_idempotency_key(event)
        if store is not None:
            store.enqueue_outbox(
                event_id=event["event_id"],
                idempotency_key=idem_key,
                channel="webhook",
                payload=event,
            )
            results["webhook"] = dispatch_outbox_item(
                store=store,
                idempotency_key=idem_key,
                payload=event,
                webhook_config=wh,
                ssl_context=webhook_ssl_context,
                allow_http_for_test=allow_http_webhook_for_test,
            )
        else:
            ok, _attempts, err = send_webhook_event(
                config=wh,
                payload=event,
                idempotency_key=idem_key,
                ssl_context=webhook_ssl_context,
                allow_http_for_test=allow_http_webhook_for_test,
            )
            results["webhook"] = "SENT" if ok else f"FAILED:{err}"

    return results


def convert_legacy_json_log(
    legacy_path: str | Path, output_jsonl_path: str | Path
) -> int:
    """Safely convert legacy log-deface.json array to versioned JSONL.

    Leaves the original legacy JSON file completely untouched.
    """
    src = Path(legacy_path)
    if not src.exists():
        raise FileNotFoundError(f"Legacy log file not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Legacy log JSON must be a list of entries")

    lines: list[str] = []
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            continue
        converted = {
            "event_schema_version": "1.0.0",
            "migrated_from_legacy": True,
            "legacy_index": idx,
            "timestamp_utc": entry.get("timestamp"),
            "url": entry.get("url"),
            "legacy_result": entry.get("result"),
            "legacy_raw_score_unverified": entry.get("confidence"),
            "legacy_screenshot": entry.get("screenshot"),
            "note": (
                "Legacy score came from buggy checker.py (500x500 resize, double /255, "
                "unsliced raw logit index 0 inverted); DO NOT treat as calibrated probability."
            ),
        }
        lines.append(json.dumps(converted, ensure_ascii=False, separators=(",", ":")))

    atomic_write_text(output_jsonl_path, ("\n".join(lines) + "\n") if lines else "")
    return len(lines)
