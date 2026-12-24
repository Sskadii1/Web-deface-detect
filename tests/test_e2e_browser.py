"""Real Chromium E2E tests against isolated local fixture servers."""

from __future__ import annotations

from pathlib import Path

import pytest

from web_deface_detect.config import (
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
from web_deface_detect.demo import run_demo
from web_deface_detect.engine import MonitorEngine
from web_deface_detect.fixture_server import FixtureEnvironment
from web_deface_detect.network_policy import TestNetworkAllowance
from web_deface_detect.scheduler import run_once_batch
from web_deface_detect.storage import MonitorStore


def _make_env_config(tmp_path: Path, fx: FixtureEnvironment, *, timeout_ms: int = 10000, settle_ms: int = 200, color_scheme: str = "light") -> tuple[AppConfig, TargetConfig, TargetConfig, TestNetworkAllowance]:
    ta = TargetConfig(
        id="site-a",
        url=fx.site_a_url,
        ignore_selectors=("#live-clock",),
        allowed_hosts=("127.0.0.1",),
    )
    tb = TargetConfig(
        id="site-b",
        url=fx.site_b_url,
        ignore_selectors=("#live-clock",),
        allowed_hosts=("127.0.0.1",),
    )
    cfg = AppConfig(
        targets=(ta, tb),
        render=RenderConfig(timeout_ms=timeout_ms, settle_ms=settle_ms, color_scheme=color_scheme),
        policy=PolicyConfig(block_private_ips=True, chromium_sandbox=True),
        thresholds=ThresholdsConfig(recovery_consecutive_clean=2, recapture_confirm=True),
        ml=MLConfig(enabled=False, mode="observe"),
        storage=StorageConfig(
            data_dir=str(tmp_path),
            db_path=str(tmp_path / "monitor.db"),
            evidence_dir=str(tmp_path / "evidence"),
            events_jsonl_path=str(tmp_path / "events.jsonl"),
        ),
        alerts=AlertsConfig(console_enabled=False, jsonl_enabled=True),
        scheduler=SchedulerConfig(max_concurrency=2, max_retries=0),
    )
    allowance = TestNetworkAllowance(allowed_endpoints=fx.allowed_endpoints)
    return cfg, ta, tb, allowance


@pytest.mark.e2e
def test_e2e_all_p2_scenarios_and_edge_cases(tmp_path: Path):
    with FixtureEnvironment() as fx:
        cfg, ta, tb, allowance = _make_env_config(tmp_path, fx)
        with MonitorStore(cfg.storage.db_path) as store:
            eng = MonitorEngine(cfg, store, test_allowance=allowance)

            # 1. No baseline -> NEEDS_BASELINE
            ev_nb = eng.scan_target(ta)
            assert ev_nb["content_verdict"] == "NEEDS_BASELINE"
            assert "NO_APPROVED_BASELINE" in ev_nb["reason_codes"]

            # Approve baseline A
            draft_a = eng.capture_baseline_draft(ta)
            assert draft_a["capture_status"] == "OK"
            store.approve_baseline(
                baseline_id=draft_a["baseline_id"],
                approved_by="tester",
                reason="baseline A",
            )

            # 2. Clock change only -> UNCHANGED
            fx.set_state("site-a", "normal", clock_text="2026-12-20 12:34:56 UTC")
            ev_clk = eng.scan_target(ta)
            assert ev_clk["content_verdict"] == "UNCHANGED"

            # 3. Valid dark theme -> CHANGED (NOT SUSPECTED_DEFACEMENT)
            fx.set_state("site-a", "dark_theme_valid")
            ev_dark = eng.scan_target(ta)
            assert ev_dark["content_verdict"] in {"CHANGED", "REVIEW"}
            assert ev_dark["content_verdict"] != "SUSPECTED_DEFACEMENT"

            # 4. Legitimate article mentioning defacement keywords -> NOT SUSPECTED_DEFACEMENT
            fx.set_state("site-a", "defacement_article")
            ev_art = eng.scan_target(ta)
            assert ev_art["content_verdict"] != "SUSPECTED_DEFACEMENT"

            # 5. Footer injection below the fold (external link + iframe) -> REVIEW with named causes
            fx.set_state("site-a", "footer_injection")
            ev_foot = eng.scan_target(ta)
            assert ev_foot["content_verdict"] == "REVIEW"
            assert "SUSPICIOUS_IFRAME_ADDED" in ev_foot["reason_codes"]
            assert "SUSPICIOUS_LINK_ADDED" in ev_foot["reason_codes"]
            assert "BELOW_FOLD_CHANGE" in ev_foot["reason_codes"]

            # 6. Slow SPA waits for ready_selector
            fx.set_state("site-a", "slow_spa")
            ta_spa = TargetConfig(
                id="site-a",
                url=fx.site_a_url,
                ready_selector="#spa-ready",
                ignore_selectors=("#live-clock",),
                allowed_hosts=("127.0.0.1",),
            )
            ev_spa = eng.scan_target(ta_spa)
            assert ev_spa["capture_status"] == "OK"

            # 7. Non-OK HTTP/WAF/Blank states -> INCONCLUSIVE
            for state, expected_cap in (
                ("http_403", "HTTP_403"),
                ("http_503", "HTTP_5XX"),
                ("blank_page", "BLANK_PAGE"),
                ("waf_200", "WAF_CHALLENGE"),
            ):
                fx.set_state("site-a", state)
                ev_bad = eng.scan_target(ta)
                assert ev_bad["capture_status"] == expected_cap, f"{state}: {ev_bad}"
                assert ev_bad["content_verdict"] == "INCONCLUSIVE"

            # 8. Out-of-scope redirect MUST be blocked BEFORE trap server receives ANY request
            fx.set_state("site-a", "redirect_out_of_scope")
            ev_pol = eng.scan_target(ta)
            assert ev_pol["capture_status"] == "POLICY_BLOCKED"
            assert ev_pol["content_verdict"] == "INCONCLUSIVE"
            assert "OUT_OF_SCOPE_REDIRECT" in ev_pol["reason_codes"]
            assert fx.get_blocked_hits() == 0, "Blocked destination received a request!"

            # 9. Render profile mismatch -> NEEDS_BASELINE
            fx.set_state("site-a", "normal")
            cfg_mismatch = AppConfig(
                targets=cfg.targets,
                render=RenderConfig(timeout_ms=10000, settle_ms=200, color_scheme="dark"),
                policy=cfg.policy,
                thresholds=cfg.thresholds,
                ml=cfg.ml,
                storage=cfg.storage,
                alerts=cfg.alerts,
                scheduler=cfg.scheduler,
            )
            eng_mm = MonitorEngine(cfg_mismatch, store, test_allowance=allowance)
            ev_mm = eng_mm.scan_target(ta)
            assert ev_mm["content_verdict"] == "NEEDS_BASELINE"
            assert "BASELINE_RENDER_PROFILE_MISMATCH" in ev_mm["reason_codes"]

        # 10. Two concurrent targets: site-a timeout hang MUST NOT stop site-b
        cfg_short, ta_s, tb_s, allow_s = _make_env_config(tmp_path / "conc", fx, timeout_ms=2000, settle_ms=150)
        fx.set_state("site-a", "timeout_hang")
        fx.set_state("site-b", "normal")
        results = run_once_batch(
            config=cfg_short,
            targets=[ta_s, tb_s],
            test_allowance=allow_s,
        )
        by_id = {r["target_id"]: r for r in results}
        assert by_id["site-a"]["capture_status"] == "TIMEOUT"
        assert by_id["site-b"]["capture_status"] == "OK"


@pytest.mark.e2e
def test_e2e_full_demo_assertions(tmp_path: Path):
    summary = run_demo(output_dir=tmp_path / "demo_run", quiet=True)
    assert summary["status"] == "PASS"
    assert summary["content_open_count"] == 1
    assert summary["content_recovered_count"] == 1
    assert Path(summary["html_report"]).exists()
    html_text = Path(summary["html_report"]).read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html_text
    assert "<script" not in html_text.lower()
