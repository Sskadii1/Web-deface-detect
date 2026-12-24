"""End-to-end self-contained demo verifying the P4 #2 lifecycle with real Chromium."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .config import (
    AlertsConfig,
    AppConfig,
    MLConfig,
    PolicyConfig,
    RenderConfig,
    SchedulerConfig,
    StorageConfig,
    TargetConfig,
    ThresholdsConfig,
)
from .engine import MonitorEngine
from .fixture_server import FixtureEnvironment
from .network_policy import TestNetworkAllowance
from .storage import MonitorStore


def run_demo(*, output_dir: str | Path | None = None, quiet: bool = False) -> dict[str, Any]:
    """Run the full P4 #2 demo sequence against isolated local fixtures with ML disabled."""
    if output_dir is not None:
        workdir = Path(output_dir).resolve()
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="web_deface_demo_")).resolve()

    db_path = workdir / "monitor.db"
    evidence_dir = workdir / "evidence"
    events_path = workdir / "events.jsonl"

    def log(msg: str) -> None:
        if not quiet:
            print(msg)

    with FixtureEnvironment() as fx:
        target_a = TargetConfig(
            id="site-a",
            url=fx.site_a_url,
            ignore_selectors=("#live-clock",),
            allowed_hosts=("127.0.0.1",),
        )
        target_b = TargetConfig(
            id="site-b",
            url=fx.site_b_url,
            ignore_selectors=("#live-clock",),
            allowed_hosts=("127.0.0.1",),
        )
        config = AppConfig(
            targets=(target_a, target_b),
            render=RenderConfig(timeout_ms=15000, settle_ms=250),
            policy=PolicyConfig(block_private_ips=True, chromium_sandbox=True),
            thresholds=ThresholdsConfig(recovery_consecutive_clean=2, recapture_confirm=True),
            ml=MLConfig(enabled=False, mode="observe"),
            storage=StorageConfig(
                data_dir=str(workdir),
                db_path=str(db_path),
                evidence_dir=str(evidence_dir),
                events_jsonl_path=str(events_path),
            ),
            alerts=AlertsConfig(console_enabled=not quiet, jsonl_enabled=True),
            scheduler=SchedulerConfig(max_concurrency=2, max_retries=0),
        )
        allowance = TestNetworkAllowance(allowed_endpoints=fx.allowed_endpoints)

        store = MonitorStore(db_path)
        engine = MonitorEngine(config, store, test_allowance=allowance)

        # 1. Capture and explicitly approve baselines for A and B (demo simulates operator approval).
        log("=== Bước 1: Tạo & duyệt bản chuẩn cho site-a và site-b ===")
        draft_a = engine.capture_baseline_draft(target_a)
        assert draft_a["capture_status"] == "OK", f"Draft A failed: {draft_a}"
        bl_a = store.approve_baseline(
            baseline_id=draft_a["baseline_id"],
            approved_by="demo-operator",
            reason="Initial approved baseline for fictional fixture site-a",
        )
        draft_b = engine.capture_baseline_draft(target_b)
        assert draft_b["capture_status"] == "OK", f"Draft B failed: {draft_b}"
        bl_b = store.approve_baseline(
            baseline_id=draft_b["baseline_id"],
            approved_by="demo-operator",
            reason="Initial approved baseline for fictional fixture site-b",
        )
        ev_b_init = engine.scan_target(target_b)
        assert ev_b_init["content_verdict"] == "UNCHANGED", ev_b_init

        # 2. A changes dynamic clock -> UNCHANGED; A adds legitimate banner -> no defacement incident.
        log("=== Bước 2: site-a đổi đồng hồ (ignored) rồi đổi banner hợp lệ ===")
        fx.set_state("site-a", "normal", clock_text="2026-12-20 09:42:17 UTC")
        ev_clock = engine.scan_target(target_a)
        assert ev_clock["content_verdict"] == "UNCHANGED", f"Clock change should be UNCHANGED: {ev_clock}"

        fx.set_state("site-a", "banner_change", clock_text="2026-12-20 09:45:00 UTC")
        ev_banner = engine.scan_target(target_a)
        assert ev_banner["content_verdict"] in {"CHANGED", "REVIEW"}, ev_banner
        assert ev_banner["content_verdict"] != "SUSPECTED_DEFACEMENT", ev_banner
        content_open_after_banner = store.get_open_incidents("site-a", "CONTENT")
        assert len(content_open_after_banner) == 0, f"Banner opened content incident: {content_open_after_banner}"

        # 3. A becomes defaced -> confirmed via re-capture -> opens exactly 1 CONTENT incident.
        log("=== Bước 3: site-a bị thay nội dung chính (defaced) + xác nhận chụp lại ===")
        fx.set_state("site-a", "defaced")
        ev_defaced = engine.scan_target(target_a)
        assert ev_defaced["content_verdict"] == "SUSPECTED_DEFACEMENT", ev_defaced
        assert ev_defaced["recapture_used"] is True, "Expected confirmation re-capture"
        assert ev_defaced["incident_id"] is not None
        assert ev_defaced["evidence"]["diff_image"] and Path(ev_defaced["evidence"]["diff_image"]).exists()
        assert ev_defaced["evidence"]["html_report"] and Path(ev_defaced["evidence"]["html_report"]).exists()
        diff_image_path = ev_defaced["evidence"]["diff_image"]
        report_path = ev_defaced["evidence"]["html_report"]

        # 4. Rescan 3 times + simulate process restart -> still exactly 1 OPEN event.
        log("=== Bước 4: Quét lại 3 lần + khởi động lại tiến trình -> không lặp OPEN ===")
        for _ in range(3):
            engine.scan_target(target_a)

        store.close()
        store = MonitorStore(db_path)
        engine = MonitorEngine(config, store, test_allowance=allowance)
        engine.scan_target(target_a)

        # 5. A returns 503 -> CONTENT incident stays OPEN; B scans cleanly.
        log("=== Bước 5: site-a trả 503 -> incident nội dung vẫn OPEN; site-b vẫn quét tốt ===")
        fx.set_state("site-a", "http_503")
        ev_503 = engine.scan_target(target_a)
        assert ev_503["capture_status"] == "HTTP_5XX"
        assert ev_503["content_verdict"] == "INCONCLUSIVE"
        assert len(store.get_open_incidents("site-a", "CONTENT")) == 1

        ev_b_mid = engine.scan_target(target_b)
        assert ev_b_mid["capture_status"] == "OK" and ev_b_mid["content_verdict"] == "UNCHANGED"

        # 6. A returns normal (1st valid scan -> STILL OPEN; 2nd valid scan -> exactly 1 RECOVERED).
        log("=== Bước 6: site-a trở lại bình thường 2 lượt -> phát đúng 1 RECOVERED ===")
        fx.set_state("site-a", "normal", clock_text="2026-12-20 10:15:00 UTC")
        ev_rec_1 = engine.scan_target(target_a)
        assert ev_rec_1["content_verdict"] == "UNCHANGED"
        assert len(store.get_open_incidents("site-a", "CONTENT")) == 1, "Must NOT recover on 1st clean scan"

        ev_rec_2 = engine.scan_target(target_a)
        assert ev_rec_2["content_verdict"] == "UNCHANGED"
        assert len(store.get_open_incidents("site-a", "CONTENT")) == 0, "Must recover on 2nd clean scan"

        store.close()

    # Count CONTENT OPEN/RECOVERED events in JSONL
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    content_opens = [
        e for e in events if e.get("target_id") == "site-a" and e.get("incident_kind") == "CONTENT" and e.get("incident_action") == "OPEN"
    ]
    content_recovereds = [
        e for e in events if e.get("target_id") == "site-a" and e.get("incident_kind") == "CONTENT" and e.get("incident_action") == "RECOVERED"
    ]
    assert len(content_opens) == 1, f"Expected 1 CONTENT OPEN, got {len(content_opens)}"
    assert len(content_recovereds) == 1, f"Expected 1 CONTENT RECOVERED, got {len(content_recovereds)}"

    summary = {
        "status": "PASS",
        "demo_dir": str(workdir),
        "db_path": str(db_path),
        "events_jsonl": str(events_path),
        "html_report": str(report_path),
        "diff_image": str(diff_image_path),
        "baseline_a_id": bl_a["baseline_id"],
        "baseline_b_id": bl_b["baseline_id"],
        "total_events": len(events),
        "content_open_count": len(content_opens),
        "content_recovered_count": len(content_recovereds),
        "ml_status": ev_defaced["ml_status"],
        "sample_open_event": content_opens[0],
        "sample_recovered_event": content_recovereds[0],
    }
    log("\n=== DEMO THÀNH CÔNG (Tất cả assertions đều PASS) ===")
    log(f"Thư mục dữ liệu demo : {workdir}")
    log(f"Báo cáo HTML tĩnh    : {report_path}")
    log(f"Ảnh diff             : {diff_image_path}")
    log(f"Nhật ký JSONL        : {events_path}")
    log(f"Cơ sở dữ liệu SQLite : {db_path}")
    log(f"CONTENT OPEN={len(content_opens)}, CONTENT RECOVERED={len(content_recovereds)}")
    return summary
