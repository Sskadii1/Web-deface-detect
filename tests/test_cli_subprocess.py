"""Real subprocess CLI verification tests (NO Python function shortcuts)."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from playwright.sync_api import sync_playwright

from web_deface_detect.fixture_server import FixtureEnvironment

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKER = REPO_ROOT / "checker.py"


def _run_cli(args: list[str], *, env_extra: dict[str, str] | None = None, timeout: int = 45) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(CHECKER), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )


def _write_cfg(path: Path, data_dir: Path, fx: FixtureEnvironment, *, interval_sec: int = 1) -> Path:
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
        "alerts": {"console_enabled": True, "jsonl_enabled": True},
        "scheduler": {"max_concurrency": 2, "default_interval_sec": interval_sec, "max_retries": 0, "jitter_ratio": 0.0},
        "targets": [
            {
                "id": "site-a",
                "url": fx.site_a_url,
                "interval_sec": interval_sec,
                "allowed_hosts": ["127.0.0.1"],
                "ignore_selectors": ["#live-clock"],
            },
            {
                "id": "site-b",
                "url": fx.site_b_url,
                "interval_sec": interval_sec,
                "allowed_hosts": ["127.0.0.1"],
                "ignore_selectors": ["#live-clock"],
            },
        ],
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.e2e
def test_cli_subprocess_full_lifecycle_and_offline_report(tmp_path: Path):
    # 1. Help & doctor & missing config
    p_help = _run_cli(["--help"])
    assert p_help.returncode == 0
    for cmd in ("doctor", "baseline", "scan", "watch", "report", "demo", "migrate-legacy-log"):
        assert cmd in p_help.stdout

    p_miss = _run_cli(["scan", "--once"])
    assert p_miss.returncode == 2

    p_doc = _run_cli(["doctor", "--json"])
    assert p_doc.returncode == 0
    assert json.loads(p_doc.stdout)["ml_status"] == "DISABLED"

    data_dir = tmp_path / "data"
    with FixtureEnvironment() as fx:
        cfg_path = _write_cfg(tmp_path / "cfg.yaml", data_dir, fx)
        env_allow = {
            "WEB_DEFACE_TEST_ALLOW_ENDPOINTS": f"127.0.0.1:{fx.site_a_port},127.0.0.1:{fx.site_b_port}"
        }

        # 2. Baseline capture / list / approve / capture v2 / approve / rollback
        p_cap = _run_cli(["baseline", "--config", str(cfg_path), "--json", "capture"], env_extra=env_allow)
        assert p_cap.returncode == 0, p_cap.stderr
        drafts = {d["target_id"]: d for d in json.loads(p_cap.stdout)}
        assert drafts["site-a"]["capture_status"] == "OK"
        assert drafts["site-b"]["capture_status"] == "OK"

        bl_a1 = drafts["site-a"]["baseline_id"]
        bl_b1 = drafts["site-b"]["baseline_id"]
        for bl_id in (bl_a1, bl_b1):
            p_app = _run_cli(
                ["baseline", "--config", str(cfg_path), "--json", "approve", "--id", bl_id, "--by", "cli-op", "--reason", "init"],
                env_extra=env_allow,
            )
            assert p_app.returncode == 0, p_app.stderr

        p_cap2 = _run_cli(["baseline", "--config", str(cfg_path), "--json", "capture", "--target", "site-a"], env_extra=env_allow)
        bl_a2 = json.loads(p_cap2.stdout)[0]["baseline_id"]
        assert _run_cli(["baseline", "--config", str(cfg_path), "approve", "--id", bl_a2, "--by", "cli-op", "--reason", "v2"]).returncode == 0
        p_rb = _run_cli(["baseline", "--config", str(cfg_path), "--json", "rollback", "--target", "site-a", "--by", "cli-op", "--reason", "revert"])
        assert p_rb.returncode == 0
        assert json.loads(p_rb.stdout)["baseline_id"] == bl_a1

        p_list = _run_cli(["baseline", "--config", str(cfg_path), "--json", "list", "--target", "site-a"])
        assert p_list.returncode == 0 and len(json.loads(p_list.stdout)) == 2

        # 3. Clock + banner -> 0 CONTENT OPEN
        fx.set_state("site-a", "normal", clock_text="2026-12-20 11:11:11 UTC")
        assert _run_cli(["scan", "--config", str(cfg_path), "--once", "--target", "site-a"], env_extra=env_allow).returncode == 0
        fx.set_state("site-a", "banner_change", clock_text="2026-12-20 11:12:00 UTC")
        p_ban = _run_cli(["scan", "--config", str(cfg_path), "--once", "--json", "--target", "site-a"], env_extra=env_allow)
        assert p_ban.returncode == 0
        assert json.loads(p_ban.stdout)[0]["content_verdict"] != "SUSPECTED_DEFACEMENT"

        # 4. Defaced -> exit 10, 1 CONTENT OPEN; rescan 3x across fresh subprocesses -> SAME incident_id, no dup OPEN
        fx.set_state("site-a", "defaced")
        p_def = _run_cli(["scan", "--config", str(cfg_path), "--once", "--json", "--target", "site-a"], env_extra=env_allow)
        assert p_def.returncode == 10
        def_ev = json.loads(p_def.stdout)[0]
        assert def_ev["content_verdict"] == "SUSPECTED_DEFACEMENT"
        assert def_ev["recapture_used"] is True
        content_inc_id = def_ev["incident_id"]

        for _ in range(3):
            pr = _run_cli(["scan", "--config", str(cfg_path), "--once", "--json", "--target", "site-a"], env_extra=env_allow)
            assert pr.returncode == 10
            assert json.loads(pr.stdout)[0]["incident_id"] == content_inc_id

        # 5. Recovery streak test: clean -> 503 -> clean -> clean (ONLY final clean emits RECOVERED)
        fx.set_state("site-a", "normal", clock_text="2026-12-20 11:20:00 UTC")
        p_c1 = _run_cli(["scan", "--config", str(cfg_path), "--once", "--json", "--target", "site-a"], env_extra=env_allow)
        assert p_c1.returncode == 0 and json.loads(p_c1.stdout)[0]["content_verdict"] == "UNCHANGED"

        fx.set_state("site-a", "http_503")
        p_503 = _run_cli(["scan", "--config", str(cfg_path), "--once", "--json", "--target", "site-a"], env_extra=env_allow)
        assert p_503.returncode == 0 and json.loads(p_503.stdout)[0]["capture_status"] == "HTTP_5XX"

        # Site B stays clean independently while A returns 503
        p_b = _run_cli(["scan", "--config", str(cfg_path), "--once", "--json", "--target", "site-b"], env_extra=env_allow)
        assert p_b.returncode == 0 and json.loads(p_b.stdout)[0]["content_verdict"] == "UNCHANGED"

        fx.set_state("site-a", "normal", clock_text="2026-12-20 11:25:00 UTC")
        _run_cli(["scan", "--config", str(cfg_path), "--once", "--target", "site-a"], env_extra=env_allow)
        _run_cli(["scan", "--config", str(cfg_path), "--once", "--target", "site-a"], env_extra=env_allow)

        # 6. Export relative-image HTML report for defaced scan via CLI? Wait: report command exports latest scan.
        rep_out = tmp_path / "latest_rel.html"
        p_rep = _run_cli(["report", "--config", str(cfg_path), "--target", "site-a", "--relative-images", "--output", str(rep_out)])
        assert p_rep.returncode == 0 and rep_out.exists()

    # 7. Read-only SQLite + JSONL verification (never trusting console text)
    events = [
        json.loads(line)
        for line in (data_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    c_opens = [e for e in events if e.get("target_id") == "site-a" and e.get("incident_kind") == "CONTENT" and e.get("incident_action") == "OPEN"]
    c_recs = [e for e in events if e.get("target_id") == "site-a" and e.get("incident_kind") == "CONTENT" and e.get("incident_action") == "RECOVERED"]
    a_opens = [e for e in events if e.get("target_id") == "site-a" and e.get("incident_kind") == "AVAILABILITY" and e.get("incident_action") == "OPEN"]
    assert len(c_opens) == 1
    assert len(c_recs) == 1
    assert c_opens[0]["incident_id"] == c_recs[0]["incident_id"] == content_inc_id
    assert len(a_opens) == 1
    assert a_opens[0]["incident_id"] != content_inc_id

    con = sqlite3.connect(f"file:{data_dir / 'monitor.db'}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT incident_id, incident_kind, status, consecutive_clean_count FROM incidents WHERE target_id='site-a'").fetchall()
        by_kind = {r[1]: r for r in rows}
        assert by_kind["CONTENT"][0] == content_inc_id and by_kind["CONTENT"][2] == "RECOVERED"
        assert by_kind["AVAILABILITY"][2] == "RECOVERED"
    finally:
        con.close()

    # 8. Open saved HTML report (with relative images) from defaced event in offline Playwright Chromium
    from web_deface_detect.report import render_html_report

    ev_def_from_jsonl = c_opens[0]
    offline_dir = tmp_path / "offline_rep"
    offline_img_dir = offline_dir / "images"
    offline_img_dir.mkdir(parents=True)
    b_dst = offline_img_dir / "before.png"
    a_dst = offline_img_dir / "after.png"
    d_dst = offline_img_dir / "diff.png"
    b_dst.write_bytes(Path(ev_def_from_jsonl["evidence"]["baseline_viewport"]).read_bytes())
    a_dst.write_bytes(Path(ev_def_from_jsonl["evidence"]["current_viewport"]).read_bytes())
    d_dst.write_bytes(Path(ev_def_from_jsonl["evidence"]["diff_image"]).read_bytes())
    rep_html = offline_dir / "report.html"
    render_html_report(
        event=ev_def_from_jsonl,
        baseline_meta={"baseline_id": ev_def_from_jsonl["baseline_id"]},
        diff_summary=None,
        baseline_image_path=str(b_dst),
        current_image_path=str(a_dst),
        diff_image_path=str(d_dst),
        output_path=rep_html,
        embed_images=False,
    )
    external_reqs: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, chromium_sandbox=True)
        ctx = browser.new_context()
        page = ctx.new_page()
        page.route("**/*", lambda route: (external_reqs.append(route.request.url), route.abort()) if not route.request.url.startswith("file:") else route.continue_())
        page.goto(rep_html.as_uri(), wait_until="load")
        widths = page.evaluate("() => Array.from(document.querySelectorAll('img')).map(i => ({src: i.getAttribute('src'), w: i.naturalWidth}))")
        browser.close()
    assert external_reqs == []
    assert len(widths) == 3 and all(item["w"] > 0 and item["src"].startswith("images/") for item in widths)
