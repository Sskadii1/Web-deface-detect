"""Real Chromium E2E tests for single/multi-hop 302 redirects, subresources, and iframes."""

from __future__ import annotations

from pathlib import Path

import pytest

from web_deface_detect.capture import capture_target
from web_deface_detect.config import PolicyConfig, RenderConfig, TargetConfig
from web_deface_detect.fixture_server import FixtureEnvironment
from web_deface_detect.network_policy import (
    NetworkPolicyError,
    TestNetworkAllowance,
    load_test_allowance_from_env,
)


@pytest.mark.e2e
def test_multi_hop_redirects_subresources_and_iframes(tmp_path: Path):
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    render = RenderConfig(timeout_ms=10000, settle_ms=250)
    policy = PolicyConfig(block_private_ips=True, chromium_sandbox=True, max_redirects=5)

    with FixtureEnvironment() as fx:
        allowance = TestNetworkAllowance(allowed_endpoints=fx.allowed_endpoints)
        target = TargetConfig(
            id="redir-site",
            url=fx.site_a_url,
            allowed_hosts=("127.0.0.1",),
        )

        # 1. Single-hop 302 to blocked trap -> blocked_hits MUST be 0
        fx.reset_counters()
        fx.set_state("site-a", "redirect_out_of_scope")
        r1 = capture_target(
            target=target, render=render, policy=policy, evidence_dir=ev_dir, test_allowance=allowance
        )
        assert r1.capture_status == "POLICY_BLOCKED"
        assert "OUT_OF_SCOPE_REDIRECT" in r1.reason_codes
        assert fx.get_blocked_hits() == 0

        # 2. Multi-hop 302: site-a -> allowed control (/hop_to_blocked) -> blocked trap
        #    Control MUST be hit EXACTLY once (no double-fetch) and trap MUST be 0!
        fx.reset_counters()
        fx.set_state("site-a", "multi_hop_redirect_blocked")
        r2 = capture_target(
            target=target, render=render, policy=policy, evidence_dir=ev_dir, test_allowance=allowance
        )
        assert r2.capture_status == "POLICY_BLOCKED"
        assert "OUT_OF_SCOPE_REDIRECT" in r2.reason_codes
        assert fx.get_control_hits("/hop_to_blocked") == 1
        assert fx.get_blocked_hits() == 0

        # 3. Multi-hop 302 allowed chain: site-a -> /hop_ok -> /final
        #    Verify EACH hop is fetched EXACTLY ONCE (proves zero double-fetch).
        fx.reset_counters()
        fx.set_state("site-a", "multi_hop_redirect_allowed")
        r3 = capture_target(
            target=target, render=render, policy=policy, evidence_dir=ev_dir, test_allowance=allowance
        )
        assert r3.capture_status == "OK"
        assert fx.get_control_hits("/hop_ok") == 1
        assert fx.get_control_hits("/final") == 1
        assert fx.get_blocked_hits() == 0

        # 4. Subresource 302: allowed control img_ok loads (==1), img_to_blocked aborts BEFORE trap (==0)
        fx.reset_counters()
        fx.set_state("site-a", "subresource_redirect_blocked")
        r4 = capture_target(
            target=target, render=render, policy=policy, evidence_dir=ev_dir, test_allowance=allowance
        )
        assert r4.capture_status == "OK"
        assert fx.get_control_hits("/img_ok") == 1
        assert fx.get_control_hits("/img_to_blocked") == 1
        assert fx.get_blocked_hits() == 0
        assert any(b.get("reason") == "OUT_OF_SCOPE_REDIRECT" for b in r4.blocked_requests)

        # 5. Iframe direct blocked + allowed-to-blocked redirect -> trap MUST be 0
        fx.reset_counters()
        fx.set_state("site-a", "iframe_blocked_and_redirect")
        r5 = capture_target(
            target=target, render=render, policy=policy, evidence_dir=ev_dir, test_allowance=allowance
        )
        assert r5.capture_status == "OK"
        assert fx.get_control_hits("/iframe_to_blocked") == 1
        assert fx.get_blocked_hits() == 0
        assert len(r5.blocked_requests) >= 2


def test_env_test_allowance_rejects_non_loopback(monkeypatch):
    monkeypatch.setenv("WEB_DEFACE_TEST_ALLOW_ENDPOINTS", "127.0.0.1:8080,[::1]:8081")
    al = load_test_allowance_from_env()
    assert al is not None and al.allows("127.0.0.1", 8080) and al.allows("::1", 8081)

    monkeypatch.setenv("WEB_DEFACE_TEST_ALLOW_ENDPOINTS", "example.com:80")
    with pytest.raises(NetworkPolicyError):
        load_test_allowance_from_env()

    monkeypatch.setenv("WEB_DEFACE_TEST_ALLOW_ENDPOINTS", "192.168.1.1:80")
    with pytest.raises(NetworkPolicyError):
        load_test_allowance_from_env()
