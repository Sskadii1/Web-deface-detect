"""Multi-target scheduler with concurrency limits, non-overlap locks, retry/backoff/jitter, retention, and fault isolation."""

from __future__ import annotations

import concurrent.futures
import random
import sys
import threading
import time
from typing import Any

from .alerts import flush_pending_events
from .config import AppConfig, TargetConfig
from .engine import MonitorEngine
from .ml import MLAdapter
from .network_policy import TestNetworkAllowance
from .storage import MonitorStore

TRANSIENT_CAPTURE_STATUSES = frozenset({"TIMEOUT", "NETWORK_ERROR", "HTTP_5XX"})


def scan_target_with_retry(
    *,
    config: AppConfig,
    target: TargetConfig,
    ml_adapter: MLAdapter | None = None,
    test_allowance: TestNetworkAllowance | None = None,
    console_stream: Any = None,
    evidence_write_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Run a target scan in its own SQLite connection with bounded retry on transient failures."""
    store = MonitorStore(config.storage.db_path)
    try:
        engine = MonitorEngine(
            config,
            store,
            ml_adapter=ml_adapter,
            test_allowance=test_allowance,
        )
        max_retries = config.scheduler.max_retries
        last_event: dict[str, Any] | None = None
        for attempt in range(max_retries + 1):
            if evidence_write_lock is not None:
                with evidence_write_lock:
                    last_event = engine.scan_target(target, console_stream=console_stream)
            else:
                last_event = engine.scan_target(target, console_stream=console_stream)
            if last_event["capture_status"] not in TRANSIENT_CAPTURE_STATUSES:
                break
            if attempt < max_retries:
                delay = config.scheduler.backoff_base_sec * (2 ** attempt)
                delay += random.uniform(0.0, delay * config.scheduler.jitter_ratio)
                time.sleep(min(delay, 10.0))
        return last_event  # type: ignore[return-value]
    except Exception as exc:
        # Fault isolation: never crash other targets, ALWAYS log and flag internal_error.
        print(
            f"[ERROR] Worker failure for target={target.id}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return {
            "target_id": target.id,
            "capture_status": "INTERNAL_ERROR",
            "content_verdict": "INCONCLUSIVE",
            "ml_status": "UNAVAILABLE",
            "reason_codes": ["WORKER_EXCEPTION"],
            "internal_error": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        store.close()


def run_once_batch(
    *,
    config: AppConfig,
    targets: list[TargetConfig],
    ml_adapter: MLAdapter | None = None,
    test_allowance: TestNetworkAllowance | None = None,
    console_stream: Any = None,
) -> list[dict[str, Any]]:
    """Scan multiple targets concurrently respecting max_concurrency."""
    if not targets:
        return []
    # Ensure SQLite schema/WAL is initialized once & replay any pending post-commit alerts.
    with MonitorStore(config.storage.db_path) as store:
        flush_pending_events(
            store=store,
            alerts_config=config.alerts,
            events_jsonl_path=config.storage.events_jsonl_path,
            max_jsonl_bytes=config.storage.max_jsonl_bytes,
        )
    shared_ml = ml_adapter or MLAdapter(config.ml)
    max_workers = max(1, min(config.scheduler.max_concurrency, len(targets)))
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                scan_target_with_retry,
                config=config,
                target=t,
                ml_adapter=shared_ml,
                test_allowance=test_allowance,
                console_stream=console_stream,
            ): t.id
            for t in targets
        }
        for fut in concurrent.futures.as_completed(futs):
            tid = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                print(
                    f"[ERROR] Unhandled batch future failure for target={tid}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                results.append(
                    {
                        "target_id": tid,
                        "capture_status": "INTERNAL_ERROR",
                        "content_verdict": "INCONCLUSIVE",
                        "ml_status": "UNAVAILABLE",
                        "reason_codes": ["WORKER_EXCEPTION"],
                        "internal_error": True,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    results.sort(key=lambda r: r.get("target_id", ""))
    return results


class WatchScheduler:
    """Long-running per-target scheduler with non-overlap locks, retention, and graceful shutdown."""

    def __init__(
        self,
        config: AppConfig,
        *,
        target_ids: set[str] | None = None,
        ml_adapter: MLAdapter | None = None,
        test_allowance: TestNetworkAllowance | None = None,
    ) -> None:
        self.config = config
        self.targets = [
            t
            for t in config.targets
            if t.enabled and (target_ids is None or t.id in target_ids)
        ]
        self.ml_adapter = ml_adapter or MLAdapter(config.ml)
        self.test_allowance = test_allowance
        self._stop_event = threading.Event()
        self._target_locks: dict[str, threading.Lock] = {
            t.id: threading.Lock() for t in self.targets
        }
        self._next_due: dict[str, float] = {t.id: 0.0 for t in self.targets}
        self._evidence_write_lock = threading.Lock()
        self._next_retention_at: float = 0.0
        self.error_count: int = 0
        self.error_reasons: list[str] = []

    def stop(self) -> None:
        self._stop_event.set()

    def run_maintenance(self) -> dict[str, Any]:
        """Replay pending alerts and run evidence retention safely under write lock."""
        with MonitorStore(self.config.storage.db_path) as store:
            replayed = flush_pending_events(
                store=store,
                alerts_config=self.config.alerts,
                events_jsonl_path=self.config.storage.events_jsonl_path,
                max_jsonl_bytes=self.config.storage.max_jsonl_bytes,
            )
            ret = store.enforce_retention(
                self.config.storage.evidence_dir,
                retention_days=self.config.storage.retention_days,
                max_storage_bytes=self.config.storage.max_storage_bytes,
                write_lock=self._evidence_write_lock,
            )
            db_ok, db_bytes = store.check_db_size(self.config.storage.max_db_bytes)
            if not db_ok:
                print(
                    f"[WARN] SQLite DB size {db_bytes} exceeds limit {self.config.storage.max_db_bytes}",
                    file=sys.stderr,
                )
        return {"replayed": replayed, "retention": ret, "db_ok": db_ok, "db_bytes": db_bytes}

    def run_forever(self, *, max_cycles: int | None = None, console_stream: Any = None) -> int:
        if not self.targets:
            print("[WARN] WatchScheduler has no enabled targets; exiting immediately.", file=sys.stderr)
            return 0

        # Ensure schema initialized & replay pending events on startup.
        try:
            self.run_maintenance()
        except Exception as exc:
            self.error_count += 1
            msg = f"maintenance_startup:{type(exc).__name__}:{exc}"
            self.error_reasons.append(msg)
            print(f"[ERROR] Startup maintenance failed: {msg}", file=sys.stderr)
        self._next_retention_at = time.monotonic() + self.config.storage.retention_interval_sec

        cycles = 0
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, self.config.scheduler.max_concurrency)
        ) as pool:
            active: dict[concurrent.futures.Future[Any], str] = {}
            while not self._stop_event.is_set():
                now = time.monotonic()
                done = [f for f in active if f.done()]
                for f in done:
                    tid = active.pop(f)
                    lock = self._target_locks[tid]
                    if lock.locked():
                        lock.release()
                    cycles += 1
                    try:
                        res = f.result()
                        if isinstance(res, dict) and (
                            res.get("internal_error")
                            or "WORKER_EXCEPTION" in (res.get("reason_codes") or ())
                        ):
                            self.error_count += 1
                            reason = f"{tid}:{res.get('error') or res.get('reason_codes')}"
                            self.error_reasons.append(reason)
                            print(f"[ERROR] Watch cycle error: {reason}", file=sys.stderr)
                    except Exception as exc:
                        self.error_count += 1
                        reason = f"{tid}:{type(exc).__name__}:{exc}"
                        self.error_reasons.append(reason)
                        print(f"[ERROR] Watch future exception: {reason}", file=sys.stderr)

                if now >= self._next_retention_at and not active:
                    try:
                        self.run_maintenance()
                    except Exception as exc:
                        self.error_count += 1
                        msg = f"maintenance:{type(exc).__name__}:{exc}"
                        self.error_reasons.append(msg)
                        print(f"[ERROR] Scheduled maintenance failed: {msg}", file=sys.stderr)
                    self._next_retention_at = now + self.config.storage.retention_interval_sec

                if max_cycles is not None and cycles >= max_cycles and not active:
                    break

                for t in self.targets:
                    if self._stop_event.is_set():
                        break
                    if max_cycles is not None and (cycles + len(active)) >= max_cycles:
                        break
                    if now >= self._next_due[t.id]:
                        lock = self._target_locks[t.id]
                        if lock.acquire(blocking=False):
                            jitter = random.uniform(
                                0.0, t.interval_sec * self.config.scheduler.jitter_ratio
                            )
                            self._next_due[t.id] = now + t.interval_sec + jitter
                            fut = pool.submit(
                                scan_target_with_retry,
                                config=self.config,
                                target=t,
                                ml_adapter=self.ml_adapter,
                                test_allowance=self.test_allowance,
                                console_stream=console_stream,
                                evidence_write_lock=self._evidence_write_lock,
                            )
                            active[fut] = t.id

                time.sleep(0.1)

            # Graceful wait for in-flight jobs
            for f in list(active):
                tid = active[f]
                try:
                    res = f.result(timeout=30)
                    if isinstance(res, dict) and res.get("internal_error"):
                        self.error_count += 1
                        self.error_reasons.append(f"{tid}:{res.get('error')}")
                except Exception as exc:
                    self.error_count += 1
                    self.error_reasons.append(f"{tid}:{type(exc).__name__}:{exc}")
                    print(f"[ERROR] Watch shutdown exception for {tid}: {exc}", file=sys.stderr)
                lock = self._target_locks[tid]
                if lock.locked():
                    lock.release()
        if self.error_count > 0:
            print(
                f"[WARN] Watch completed with errors={self.error_count} reasons={self.error_reasons[:10]}",
                file=sys.stderr,
            )
        return cycles
