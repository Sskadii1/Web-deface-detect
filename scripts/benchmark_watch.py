"""Repeatable short watch-mode benchmark script (local fictional fixtures only).

Measures CLI startup latency, per-scan duration p50/p95 (linear interpolation),
Python root RSS + full recursive process-tree USS (avoids shared DLL double-counting),
leftover Chromium processes, and disk growth.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from web_deface_detect.fixture_server import FixtureEnvironment  # noqa: E402


def _chromium_pids() -> set[int]:
    out: set[int] = set()
    for p in psutil.process_iter(["pid", "name"]):
        try:
            name = (p.info["name"] or "").lower()
            if "chrome" in name or "chromium" in name:
                out.add(p.info["pid"])
        except Exception:
            pass
    return out


def _tree_mem_mb(root_pid: int) -> tuple[float, float, int]:
    try:
        root = psutil.Process(root_pid)
        py_rss = root.memory_info().rss / (1024 * 1024)
        children = root.children(recursive=True)
        total_bytes = 0
        for p in [root, *children]:
            try:
                mi = p.memory_full_info()
                total_bytes += getattr(mi, "uss", mi.rss)
            except Exception:
                try:
                    total_bytes += p.memory_info().rss
                except Exception:
                    pass
        return py_rss, total_bytes / (1024 * 1024), len(children)
    except Exception:
        return 0.0, 0.0, 0


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles-per-target", type=int, default=20)
    parser.add_argument("--output", default="benchmark_watch_soak.json")
    args = parser.parse_args()

    checker = ROOT / "checker.py"
    startup_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(checker), "--version"], check=True, stdout=subprocess.DEVNULL)
        startup_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

    before_chrome = _chromium_pids()
    total_target_cycles = args.cycles_per_target * 2

    with tempfile.TemporaryDirectory(prefix="wdd_bench_") as td:
        td_path = Path(td)
        data_dir = td_path / "data"
        data_dir.mkdir()
        with FixtureEnvironment() as fx:
            env = os.environ.copy()
            env["WEB_DEFACE_TEST_ALLOW_ENDPOINTS"] = (
                f"127.0.0.1:{fx.site_a_port},127.0.0.1:{fx.site_b_port}"
            )
            cfg = {
                "render": {"timeout_ms": 15000, "settle_ms": 200},
                "policy": {"block_private_ips": True, "chromium_sandbox": True},
                "thresholds": {"recovery_consecutive_clean": 2, "recapture_confirm": True},
                "ml": {"enabled": False, "mode": "observe"},
                "storage": {
                    "data_dir": str(data_dir),
                    "db_path": str(data_dir / "monitor.db"),
                    "evidence_dir": str(data_dir / "evidence"),
                    "events_jsonl_path": str(data_dir / "events.jsonl"),
                },
                "alerts": {"console_enabled": False, "jsonl_enabled": True},
                "scheduler": {"max_concurrency": 2, "default_interval_sec": 1, "max_retries": 0, "jitter_ratio": 0.0},
                "targets": [
                    {"id": "site-a", "url": fx.site_a_url, "interval_sec": 1, "allowed_hosts": ["127.0.0.1"], "ignore_selectors": ["#live-clock"]},
                    {"id": "site-b", "url": fx.site_b_url, "interval_sec": 1, "allowed_hosts": ["127.0.0.1"], "ignore_selectors": ["#live-clock"]},
                ],
            }
            cfg_path = td_path / "soak.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            cap = subprocess.run(
                [sys.executable, str(checker), "baseline", "--config", str(cfg_path), "--json", "capture"],
                env=env, capture_output=True, text=True, check=True,
            )
            for d in json.loads(cap.stdout):
                subprocess.run(
                    [sys.executable, str(checker), "baseline", "--config", str(cfg_path), "approve", "--id", d["baseline_id"], "--by", "bench", "--reason", "init"],
                    env=env, capture_output=True, text=True, check=True,
                )

            disk_before = sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file())
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                [sys.executable, str(checker), "watch", "--config", str(cfg_path), "--max-cycles", str(total_target_cycles)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            mem = {"py_rss": 0.0, "tree_uss": 0.0, "children": 0}
            done = threading.Event()

            def _sample() -> None:
                while not done.is_set():
                    pr, tu, cc = _tree_mem_mb(proc.pid)
                    mem["py_rss"] = max(mem["py_rss"], pr)
                    mem["tree_uss"] = max(mem["tree_uss"], tu)
                    mem["children"] = max(mem["children"], cc)
                    time.sleep(0.25)

            thr = threading.Thread(target=_sample, daemon=True)
            thr.start()
            _out, err = proc.communicate(timeout=300)
            done.set()
            thr.join(timeout=2)
            wall_s = time.perf_counter() - t0
            disk_after = sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file())

            events = [json.loads(line) for line in (data_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            durations = sorted(float(e["duration_ms"]) for e in events)
            per_target = {tid: sum(1 for e in events if e["target_id"] == tid) for tid in ("site-a", "site-b")}
            errors = [e for e in events if e["capture_status"] != "OK"]

    time.sleep(1.0)
    leftover = sorted(_chromium_pids() - before_chrome)
    result = {
        "test_label": "SHORT_WATCH_SOAK_LOCAL_FIXTURE",
        "target_cycles_per_target": args.cycles_per_target,
        "achieved_scans_total": len(events),
        "achieved_scans_per_target": per_target,
        "watch_exit_code": proc.returncode,
        "errors_count": len(errors),
        "total_wall_sec": round(wall_s, 2),
        "cli_startup_ms_raw": startup_ms,
        "cli_startup_p50_ms": round(statistics.median(startup_ms), 2),
        "scan_duration_ms_raw": durations,
        "scan_duration_p50_ms": round(_pct(durations, 0.50), 2),
        "scan_duration_p95_ms": round(_pct(durations, 0.95), 2),
        "python_root_peak_rss_mb": round(mem["py_rss"], 2),
        "process_tree_peak_uss_mb": round(mem["tree_uss"], 2),
        "max_child_processes_observed": mem["children"],
        "leftover_chromium_count": len(leftover),
        "disk_growth_bytes": disk_after - disk_before,
        "stderr_tail": err[-400:] if err else "",
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "scan_duration_ms_raw"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
