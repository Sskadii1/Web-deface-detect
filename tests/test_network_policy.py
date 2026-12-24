"""Unit tests for URL validation, IPv4/IPv6 blocking, scope checks, and redaction."""

from __future__ import annotations

import ipaddress

import pytest

from web_deface_detect.network_policy import (
    NetworkPolicyError,
    TestNetworkAllowance,
    is_blocked_ip,
    redact_text,
    redact_url,
    validate_url_policy,
)


@pytest.mark.parametrize(
    "bad_url,expected_code",
    [
        ("file:///etc/passwd", "DISALLOWED_SCHEME"),
        ("javascript:alert(1)", "DISALLOWED_SCHEME"),
        ("ftp://example.com/a", "DISALLOWED_SCHEME"),
        ("https://user:pass@example.com/", "USERINFO_FORBIDDEN"),
        ("http://127.0.0.1/", "BLOCKED_LOOPBACK_IP"),
        ("http://[::1]/", "BLOCKED_LOOPBACK_IP"),
        ("http://10.0.0.1/", "BLOCKED_PRIVATE_IP"),
        ("http://172.16.5.4/", "BLOCKED_PRIVATE_IP"),
        ("http://192.168.1.1/", "BLOCKED_PRIVATE_IP"),
        ("http://169.254.169.254/latest/meta-data/", "BLOCKED_METADATA_IP"),
        ("http://[fd00:ec2::254]/", "BLOCKED_METADATA_IP"),
        ("http://[::ffff:127.0.0.1]/", "BLOCKED_LOOPBACK_IP"),
        ("http://metadata.google.internal/computeMetadata/v1/", "BLOCKED_METADATA_HOST"),
        ("http://0.0.0.0/", "BLOCKED_UNSPECIFIED_IP"),
    ],
)
def test_blocked_urls(bad_url: str, expected_code: str):
    with pytest.raises(NetworkPolicyError) as exc_info:
        validate_url_policy(
            bad_url,
            allowed_hosts=(),
            block_private_ips=True,
            resolve_dns=False,
        )
    assert exc_info.value.reason_code == expected_code


def test_ipv4_mapped_ipv6_private():
    blocked, code = is_blocked_ip(ipaddress.ip_address("::ffff:192.168.0.10"))
    assert blocked and code == "BLOCKED_PRIVATE_IP"


def test_scope_enforcement_and_test_allowance():
    allowance = TestNetworkAllowance(allowed_endpoints=frozenset({("127.0.0.1", 8123)}))
    ok = validate_url_policy(
        "http://127.0.0.1:8123/home",
        allowed_hosts=("127.0.0.1",),
        test_allowance=allowance,
    )
    assert ok.port == 8123

    # Different port on loopback MUST still be blocked
    with pytest.raises(NetworkPolicyError) as exc:
        validate_url_policy(
            "http://127.0.0.1:9999/secret",
            allowed_hosts=("127.0.0.1",),
            test_allowance=allowance,
        )
    assert exc.value.reason_code == "BLOCKED_LOOPBACK_IP"

    # Out-of-scope public host blocked
    with pytest.raises(NetworkPolicyError) as exc2:
        validate_url_policy(
            "https://other.example/",
            allowed_hosts=("allowed.example",),
            resolve_dns=False,
        )
    assert exc2.value.reason_code == "OUT_OF_SCOPE_HOST"


def test_redaction():
    url = "https://user:pw@example.com/path?token=secret123&page=2&api_key=xyz#frag"
    red = redact_url(url)
    assert "secret123" not in red
    assert "xyz" not in red
    assert "pw" not in red
    assert "page=2" in red
    assert "#frag" not in red

    txt = "Authorization: Bearer supersecret; token=abc123"
    cleaned = redact_text(txt)
    assert "supersecret" not in cleaned
    assert "abc123" not in cleaned
