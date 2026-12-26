"""Command-line interface for Web-deface-detect."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .alerts import convert_legacy_json_log
from .config import AppConfig, ConfigError, TargetConfig, load_config
from .dataset_prep import plan_corpus_split, validate_raw_corpus, verify_split_lock
from .demo import run_demo
from .engine import MonitorEngine
from .eval_harness import LeakageError, evaluate_dataset
from .evidence import check_free_space
from .lifecycle_eval import evaluate_runtime_lifecycle, load_jsonl_events
from .ml import MLAdapter, MLStartupError
from .network_policy import NetworkPolicyError, load_test_allowance_from_env
from .replay import replay_bundle
from .report import render_html_report
from .scheduler import WatchScheduler, run_once_batch
from .storage import BaselineError, MonitorStore

# Exit codes
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG_ERROR = 2
EXIT_ML_REQUIRED_FAILED = 3
EXIT_BASELINE_ERROR = 4
EXIT_INTERNAL_ERROR = 5
EXIT_SUSPICION_FOUND = 10


def _print_output(data: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    elif isinstance(data, dict):
        for k, v in data.items():
            print(f"{k}: {v}")
    elif isinstance(data, list):
        for item in data:
            print(json.dumps(item, ensure_ascii=False))
    else:
        print(data)


def _select_targets(config: AppConfig, target_id: str | None) -> list[TargetConfig]:
    if target_id:
        matches = [t for t in config.targets if t.id == target_id]
        if not matches:
            raise ConfigError(f"Unknown target id: {target_id}")
        return matches
    return [t for t in config.targets if t.enabled]


def _cmd_doctor(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "version": __version__,
        "python": sys.version.split()[0],
        "config_status": "NOT_PROVIDED",
        "playwright_installed": False,
        "ml_status": "DISABLED",
        "disk_ok": None,
        "disk_free_bytes": None,
    }
    try:
        import playwright  # noqa: F401

        report["playwright_installed"] = True
    except ImportError:
        report["playwright_installed"] = False

    if getattr(args, "check_browser", False):
        if not report["playwright_installed"]:
            report["browser_launch_ok"] = False
            report["browser_launch_error"] = "playwright not installed"
            _print_output(report, as_json=args.json)
            return EXIT_INTERNAL_ERROR
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, chromium_sandbox=True)
                report["browser_version"] = browser.version
                browser.close()
            report["browser_launch_ok"] = True
        except Exception as exc:
            report["browser_launch_ok"] = False
            report["browser_launch_error"] = f"{type(exc).__name__}: {exc}"
            _print_output(report, as_json=args.json)
            return EXIT_INTERNAL_ERROR

    if args.config:
        try:
            cfg = load_config(args.config)
            report["config_status"] = "OK"
            report["targets_count"] = len(cfg.targets)
            report["render_profile_hash"] = cfg.render.profile_hash()
            ok, free_b = check_free_space(cfg.storage.data_dir)
            report["disk_ok"] = ok
            report["disk_free_bytes"] = free_b

            ml = MLAdapter(cfg.ml)
            ml_res = ml.check_availability()
            report["ml_status"] = ml_res.ml_status
            report["ml_reasons"] = ml_res.reason_codes
            if cfg.ml.require_ml:
                ml.assert_startup_ready()
        except ConfigError as exc:
            report["config_status"] = f"ERROR: {exc}"
            _print_output(report, as_json=args.json)
            return EXIT_CONFIG_ERROR
        except MLStartupError as exc:
            report["ml_startup_error"] = str(exc)
            _print_output(report, as_json=args.json)
            return EXIT_ML_REQUIRED_FAILED

    _print_output(report, as_json=args.json)
    return EXIT_OK


def _cmd_baseline(args: argparse.Namespace) -> int:
    if not args.config:
        print("Error: --config is required for baseline commands", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    with MonitorStore(cfg.storage.db_path) as store:
        if args.baseline_action == "list":
            rows = store.list_baselines(args.target)
            compact = [
                {
                    "baseline_id": r["baseline_id"],
                    "target_id": r["target_id"],
                    "version": r["version"],
                    "status": r["status"],
                    "capture_status": r["capture_status"],
                    "render_profile_hash": r["render_profile_hash"],
                    "created_at_utc": r["created_at_utc"],
                    "approved_by": r["approved_by"],
                    "approved_at_utc": r["approved_at_utc"],
                }
                for r in rows
            ]
            _print_output(compact, as_json=args.json)
            return EXIT_OK

        if args.baseline_action == "capture":
            targets = _select_targets(cfg, args.target)
            try:
                allowance = load_test_allowance_from_env()
            except NetworkPolicyError as exc:
                print(f"Network policy env error: {exc}", file=sys.stderr)
                return EXIT_CONFIG_ERROR
            engine = MonitorEngine(cfg, store, test_allowance=allowance)
            drafts = [engine.capture_baseline_draft(t) for t in targets]
            _print_output(
                [
                    {
                        "baseline_id": d["baseline_id"],
                        "target_id": d["target_id"],
                        "version": d["version"],
                        "status": d["status"],
                        "capture_status": d["capture_status"],
                        "viewport_path": d["viewport_path"],
                        "content_sha256": d["content_sha256"],
                    }
                    for d in drafts
                ],
                as_json=args.json,
            )
            return EXIT_OK

        if args.baseline_action == "approve":
            try:
                approved = store.approve_baseline(
                    baseline_id=args.id,
                    approved_by=args.by,
                    reason=args.reason,
                )
            except BaselineError as exc:
                print(f"Baseline error: {exc}", file=sys.stderr)
                return EXIT_BASELINE_ERROR
            _print_output(
                {
                    "baseline_id": approved["baseline_id"],
                    "target_id": approved["target_id"],
                    "version": approved["version"],
                    "status": approved["status"],
                    "approved_by": approved["approved_by"],
                    "approved_at_utc": approved["approved_at_utc"],
                },
                as_json=args.json,
            )
            return EXIT_OK

        if args.baseline_action == "rollback":
            try:
                rolled = store.rollback_baseline(
                    target_id=args.target,
                    to_baseline_id=args.to_id,
                    approved_by=args.by,
                    reason=args.reason,
                )
            except BaselineError as exc:
                print(f"Baseline error: {exc}", file=sys.stderr)
                return EXIT_BASELINE_ERROR
            _print_output(
                {
                    "baseline_id": rolled["baseline_id"],
                    "target_id": rolled["target_id"],
                    "version": rolled["version"],
                    "status": rolled["status"],
                    "approved_by": rolled["approved_by"],
                },
                as_json=args.json,
            )
            return EXIT_OK

    return EXIT_ERROR


def _cmd_scan(args: argparse.Namespace) -> int:
    if not args.config:
        print("Error: --config is required for scan", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    try:
        cfg = load_config(args.config)
        targets = _select_targets(cfg, args.target)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    ml = MLAdapter(cfg.ml)
    try:
        ml.assert_startup_ready()
    except MLStartupError as exc:
        print(f"ML startup error: {exc}", file=sys.stderr)
        return EXIT_ML_REQUIRED_FAILED

    try:
        allowance = load_test_allowance_from_env()
    except NetworkPolicyError as exc:
        print(f"Network policy env error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    results = run_once_batch(
        config=cfg,
        targets=targets,
        ml_adapter=ml,
        test_allowance=allowance,
        console_stream=(sys.stderr if args.json else sys.stdout),
    )
    if args.json:
        _print_output(results, as_json=True)
    if any(
        r.get("internal_error") or "WORKER_EXCEPTION" in (r.get("reason_codes") or ())
        for r in results
    ):
        return EXIT_INTERNAL_ERROR
    if any(r.get("content_verdict") == "SUSPECTED_DEFACEMENT" for r in results):
        return EXIT_SUSPICION_FOUND
    return EXIT_OK


def _cmd_watch(args: argparse.Namespace) -> int:
    if not args.config:
        print("Error: --config is required for watch", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    try:
        cfg = load_config(args.config)
        target_ids = {t.id for t in _select_targets(cfg, args.target)}
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    ml = MLAdapter(cfg.ml)
    try:
        ml.assert_startup_ready()
    except MLStartupError as exc:
        print(f"ML startup error: {exc}", file=sys.stderr)
        return EXIT_ML_REQUIRED_FAILED

    try:
        allowance = load_test_allowance_from_env()
    except NetworkPolicyError as exc:
        print(f"Network policy env error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    scheduler = WatchScheduler(cfg, target_ids=target_ids, ml_adapter=ml, test_allowance=allowance)

    def _handle_stop(_signum: int, _frame: Any) -> None:
        scheduler.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_stop)
        except Exception:
            pass

    try:
        scheduler.run_forever(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        scheduler.stop()
    if scheduler.error_count > 0:
        return EXIT_INTERNAL_ERROR
    return EXIT_OK


def _cmd_report(args: argparse.Namespace) -> int:
    if not args.config:
        print("Error: --config is required for report", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    with MonitorStore(cfg.storage.db_path) as store:
        scans = store.list_scans(args.target, limit=1)
        if not scans:
            print("No scans found to report", file=sys.stderr)
            return EXIT_ERROR
        ev = scans[0]
        bl = store.get_baseline(ev["baseline_id"]) if ev.get("baseline_id") else None
        ev_paths = ev.get("evidence") or {}
        diff_summary = None
        if ev_paths.get("diff_summary") and Path(ev_paths["diff_summary"]).exists():
            diff_summary = json.loads(Path(ev_paths["diff_summary"]).read_text(encoding="utf-8"))
        out = Path(args.output)
        render_html_report(
            event=ev,
            baseline_meta=(
                {
                    "baseline_id": bl["baseline_id"],
                    "version": bl["version"],
                    "approved_by": bl["approved_by"],
                    "approved_at_utc": bl["approved_at_utc"],
                    "approval_reason": bl["approval_reason"],
                }
                if bl
                else None
            ),
            diff_summary=diff_summary,
            baseline_image_path=ev_paths.get("baseline_viewport"),
            current_image_path=ev_paths.get("current_viewport"),
            diff_image_path=ev_paths.get("diff_image"),
            output_path=out,
            embed_images=not args.relative_images,
        )
        _print_output({"report_path": str(out.resolve())}, as_json=args.json)
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    try:
        summary = run_demo(output_dir=args.output_dir, quiet=args.json)
    except FileExistsError:
        print("Demo output already exists. Choose a new directory or omit --output-dir.", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    if args.json:
        _print_output(summary, as_json=True)
    return EXIT_OK


def _cmd_migrate_legacy(args: argparse.Namespace) -> int:
    count = convert_legacy_json_log(args.input, args.output)
    _print_output({"migrated_records": count, "output": args.output}, as_json=args.json)
    return EXIT_OK


def _cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        report = evaluate_dataset(
            args.manifest,
            alpha=args.alpha,
            near_dup_max_distance=args.near_dup_distance,
            enforce_temporal=not args.no_temporal_check,
            hybrid_ml_weight=args.hybrid_ml_weight,
            strict=args.strict,
            protocol=args.protocol,
        )
    except LeakageError as exc:
        err_payload = {
            "error": exc.reason_code,
            "message": str(exc),
            "details": exc.details,
            "checked_samples": exc.checked_samples,
            "rejected_samples": exc.rejected_samples,
        }
        if args.json:
            _print_output(err_payload, as_json=True)
        else:
            print(f"Leakage error ({exc.reason_code}): {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    except Exception as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_output(report, as_json=args.json or not args.output)
    return EXIT_OK


def _cmd_replay(args: argparse.Namespace) -> int:
    try:
        report = replay_bundle(
            args.manifest,
            include_ablation=args.ablation,
        )
    except Exception as exc:
        print(f"Replay error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_output(report, as_json=args.json or not args.output)
    return EXIT_OK


def _cmd_lifecycle(args: argparse.Namespace) -> int:
    try:
        events = load_jsonl_events(args.events)
        gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8")) if args.ground_truth else None
        wins = (
            json.loads(Path(args.monitoring_windows).read_text(encoding="utf-8"))
            if args.monitoring_windows
            else None
        )
        outages = json.loads(Path(args.outages).read_text(encoding="utf-8")) if args.outages else None
        report = evaluate_runtime_lifecycle(
            events,
            ground_truth_incidents=gt,
            monitoring_windows=wins,
            outage_windows=outages,
            incident_kind=args.kind,
        )
    except Exception as exc:
        print(f"Lifecycle evaluation error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_output(report, as_json=args.json or not args.output)
    return EXIT_OK


def _cmd_dataset(args: argparse.Namespace) -> int:
    try:
        if args.dataset_action == "validate":
            report = validate_raw_corpus(
                args.manifest,
                near_dup_max_distance=args.near_dup_distance,
                min_sites_for_ci=args.min_sites_for_ci,
            )
            if args.output:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            _print_output(report, as_json=args.json or not args.output)
            return EXIT_OK

        if args.dataset_action == "split":
            plan, lock = plan_corpus_split(
                args.manifest,
                protocol=args.protocol,
                seed=args.seed,
                cutoff_utc=args.cutoff_utc,
                near_dup_max_distance=args.near_dup_distance,
                lock_output_path=args.lock_output,
            )
            if args.output:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
            _print_output(plan if not args.lock_output else {**plan, "lockfile_path": args.lock_output, "lock_sha256": lock["split_ids_sha256"]}, as_json=args.json or not args.output)
            return EXIT_OK if plan["feasible"] else EXIT_CONFIG_ERROR

        if args.dataset_action == "verify-lock":
            res = verify_split_lock(args.lock, args.manifest)
            _print_output(res, as_json=args.json or True)
            return EXIT_OK if res["ok"] else EXIT_CONFIG_ERROR
    except Exception as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_ERROR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="checker.py",
        description="Web-deface-detect: công cụ giám sát thay đổi & phát hiện nghi vấn defacement website.",
        epilog=(
            "Mã thoát: 0=OK, 1=Lỗi chung, 2=Lỗi cấu hình, 3=Thiếu ML bắt buộc, "
            "4=Lỗi baseline, 5=Lỗi nội bộ worker/trình duyệt, 10=Phát hiện nghi vấn defacement."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_doc = sub.add_parser("doctor", help="Kiểm tra môi trường, cấu hình, ổ đĩa và trạng thái ML")
    p_doc.add_argument("--config", "-c", help="Đường dẫn tệp cấu hình YAML")
    p_doc.add_argument(
        "--check-browser",
        action="store_true",
        help="Thử khởi chạy Playwright Chromium thật với sandbox bật",
    )
    p_doc.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_bl = sub.add_parser("baseline", help="Quản lý bản chuẩn (capture/list/approve/rollback)")
    p_bl.add_argument("--config", "-c", help="Đường dẫn tệp cấu hình YAML")
    p_bl.add_argument("--json", action="store_true", help="Xuất định dạng JSON")
    bl_sub = p_bl.add_subparsers(dest="baseline_action", required=True)

    p_bl_cap = bl_sub.add_parser("capture", help="Chụp bản nháp bản chuẩn (không tự duyệt)")
    p_bl_cap.add_argument("--target", help="Target ID")

    p_bl_list = bl_sub.add_parser("list", help="Liệt kê các bản chuẩn")
    p_bl_list.add_argument("--target", help="Target ID")

    p_bl_app = bl_sub.add_parser("approve", help="Duyệt một bản nháp bản chuẩn theo ID")
    p_bl_app.add_argument("--id", required=True, help="Baseline ID")
    p_bl_app.add_argument("--by", required=True, help="Tên/mã người duyệt")
    p_bl_app.add_argument("--reason", required=True, help="Lý do duyệt")

    p_bl_rb = bl_sub.add_parser("rollback", help="Quay lại bản chuẩn trước đó")
    p_bl_rb.add_argument("--target", required=True, help="Target ID")
    p_bl_rb.add_argument("--to-id", help="Baseline ID đích (mặc định bản ARCHIVED gần nhất)")
    p_bl_rb.add_argument("--by", required=True, help="Tên/mã người thực hiện")
    p_bl_rb.add_argument("--reason", required=True, help="Lý do rollback")

    p_scan = sub.add_parser("scan", help="Chạy quét một lần")
    p_scan.add_argument("--config", "-c", help="Đường dẫn tệp cấu hình YAML")
    p_scan.add_argument("--target", help="Target ID")
    p_scan.add_argument("--once", action="store_true", default=True, help="Quét một lượt rồi thoát")
    p_scan.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_watch = sub.add_parser("watch", help="Chạy giám sát liên tục theo lịch")
    p_watch.add_argument("--config", "-c", help="Đường dẫn tệp cấu hình YAML")
    p_watch.add_argument("--target", help="Target ID")
    p_watch.add_argument("--max-cycles", type=int, help="Giới hạn số lượt (dành cho test)")

    p_rep = sub.add_parser("report", help="Xuất báo cáo HTML tĩnh cho lần quét gần nhất")
    p_rep.add_argument("--config", "-c", help="Đường dẫn tệp cấu hình YAML")
    p_rep.add_argument("--target", help="Target ID")
    p_rep.add_argument("--output", "-o", required=True, help="Đường dẫn tệp HTML đầu ra")
    p_rep.add_argument(
        "--relative-images",
        action="store_true",
        help="Dùng đường dẫn ảnh tương đối thay vì nhúng base64",
    )
    p_rep.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_demo = sub.add_parser("demo", help="Chạy demo tự dựng fixture cục bộ (ML tắt)")
    p_demo.add_argument("--output-dir", help="Thư mục lưu dữ liệu demo")
    p_demo.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_mig = sub.add_parser("migrate-legacy-log", help="Chuyển đổi log-deface.json cũ sang JSONL (giữ nguyên file gốc)")
    p_mig.add_argument("--input", required=True, help="Tệp log JSON cũ")
    p_mig.add_argument("--output", required=True, help="Tệp JSONL đích")
    p_mig.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_eval = sub.add_parser(
        "evaluate",
        help="Đánh giá bộ dữ liệu train/val/test với kiểm tra leakage, hiệu chuẩn và conformal prediction",
    )
    p_eval.add_argument("--manifest", required=True, help="Đường dẫn tệp manifest JSON/JSONL")
    p_eval.add_argument("--output", "-o", help="Đường dẫn tệp báo cáo JSON đầu ra")
    p_eval.add_argument("--alpha", type=float, default=0.05, help="Mức lỗi conformal alpha (mặc định 0.05)")
    p_eval.add_argument(
        "--near-dup-distance",
        type=int,
        default=4,
        help="Ngưỡng khoảng cách Hamming dHash phát hiện near-duplicate giữa các split (mặc định 4)",
    )
    p_eval.add_argument(
        "--no-temporal-check",
        action="store_true",
        help="Tắt kiểm tra thứ tự thời gian giữa các split",
    )
    p_eval.add_argument(
        "--hybrid-ml-weight",
        type=float,
        default=0.5,
        help="Trọng số điểm ML trong chế độ hybrid [0, 1] (mặc định 0.5)",
    )
    p_eval.add_argument(
        "--strict",
        action="store_true",
        help="Chế độ benchmark nghiêm ngặt: yêu cầu train/val/cal/test và không dùng latency chung",
    )
    p_eval.add_argument(
        "--protocol",
        choices=("protocol_b_new_sites", "protocol_a_known_sites_future"),
        help="Giao thức tách dữ liệu: Protocol B (site mới) hoặc Protocol A (site cũ, quan sát tương lai)",
    )
    p_eval.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_replay = sub.add_parser(
        "replay",
        help="Chạy replay offline qua compare_snapshots + evaluate_diff thật và tùy chọn ablation",
    )
    p_replay.add_argument("--manifest", required=True, help="Đường dẫn tệp replay bundle JSON")
    p_replay.add_argument("--output", "-o", help="Đường dẫn tệp báo cáo JSON đầu ra")
    p_replay.add_argument(
        "--ablation",
        action="store_true",
        help="Chạy ablation từng nhóm đặc trưng trên cùng tập replay",
    )
    p_replay.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_lc = sub.add_parser(
        "lifecycle",
        help="Đánh giá log vòng đời sự kiện runtime (OPEN/UPDATE/RECOVERED) offline",
    )
    p_lc.add_argument("--events", required=True, help="Đường dẫn tệp events.jsonl runtime")
    p_lc.add_argument("--ground-truth", help="Đường dẫn tệp JSON danh sách sự cố có nhãn")
    p_lc.add_argument("--monitoring-windows", help="Đường dẫn tệp JSON các khoảng giám sát UTC [start, end)")
    p_lc.add_argument("--outages", help="Đường dẫn tệp JSON các khoảng mất giám sát UTC [start, end)")
    p_lc.add_argument("--kind", default="CONTENT", help="Loại sự cố cần đánh giá (mặc định CONTENT)")
    p_lc.add_argument("--output", "-o", help="Đường dẫn tệp báo cáo JSON đầu ra")
    p_lc.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_ds = sub.add_parser("dataset", help="Kiểm kê, xác thực và lập kế hoạch split corpus thô offline (P6A)")
    ds_sub = p_ds.add_subparsers(dest="dataset_action", required=True)

    p_ds_val = ds_sub.add_parser("validate", help="Kiểm kê và cách ly bản ghi không đủ điều kiện")
    p_ds_val.add_argument("--manifest", required=True, help="Đường dẫn tệp corpus thô JSON/JSONL")
    p_ds_val.add_argument("--near-dup-distance", type=int, default=4, help="Ngưỡng dHash near-duplicate")
    p_ds_val.add_argument("--min-sites-for-ci", type=int, default=10, help="Ngưỡng site tối thiểu cho bootstrap CI")
    p_ds_val.add_argument("--output", "-o", help="Đường dẫn tệp báo cáo JSON đầu ra")
    p_ds_val.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_ds_sp = ds_sub.add_parser("split", help="Lập kế hoạch split train/val/cal/test tất định (Protocol A/B)")
    p_ds_sp.add_argument("--manifest", required=True, help="Đường dẫn tệp corpus thô JSON/JSONL")
    p_ds_sp.add_argument(
        "--protocol",
        choices=("protocol_b_new_sites", "protocol_a_known_sites_future"),
        default="protocol_b_new_sites",
    )
    p_ds_sp.add_argument("--seed", type=int, default=42, help="Seed tất định")
    p_ds_sp.add_argument("--cutoff-utc", help="Chỉ lấy mẫu có timestamp_utc <= cutoff_utc")
    p_ds_sp.add_argument("--near-dup-distance", type=int, default=4, help="Ngưỡng dHash near-duplicate")
    p_ds_sp.add_argument("--output", "-o", help="Đường dẫn tệp split plan JSON đầu ra")
    p_ds_sp.add_argument("--lock-output", help="Đường dẫn tệp lockfile JSON đầu ra")
    p_ds_sp.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    p_ds_vl = ds_sub.add_parser("verify-lock", help="Kiểm tra toàn vẹn split lockfile")
    p_ds_vl.add_argument("--lock", required=True, help="Đường dẫn tệp lockfile JSON")
    p_ds_vl.add_argument("--manifest", required=True, help="Đường dẫn tệp corpus thô JSON/JSONL")
    p_ds_vl.add_argument("--json", action="store_true", help="Xuất định dạng JSON")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_CONFIG_ERROR
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "baseline":
        return _cmd_baseline(args)
    if args.command == "scan":
        return _cmd_scan(args)
    if args.command == "watch":
        return _cmd_watch(args)
    if args.command == "report":
        return _cmd_report(args)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "migrate-legacy-log":
        return _cmd_migrate_legacy(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "lifecycle":
        return _cmd_lifecycle(args)
    if args.command == "dataset":
        return _cmd_dataset(args)
    parser.print_help()
    return EXIT_CONFIG_ERROR
