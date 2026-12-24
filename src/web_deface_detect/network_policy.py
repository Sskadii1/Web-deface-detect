"""URL validation, SSRF/IPv4/IPv6 blocking, scope checks, and redaction.

NOTE: Application-layer DNS resolution checks cannot fully prevent DNS rebinding
or TOCTOU issues. Production deployments must additionally enforce egress rules
outside this process (firewall, network namespace, or egress proxy).
"""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

METADATA_HOSTNAMES = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
        "instance-data.ec2.internal",
    }
)

METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("169.254.170.2"),
        ipaddress.ip_address("100.100.100.200"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)

SENSITIVE_PARAM_PATTERNS = re.compile(
    r"(token|key|secret|pass|pwd|auth|sig|signature|session|sid|jwt|code|cookie|cred|api)",
    re.IGNORECASE,
)


class NetworkPolicyError(ValueError):
    """Raised when a URL violates the configured network policy."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True)
class ParsedURL:
    scheme: str
    host: str
    port: int
    raw_url: str


@dataclass(frozen=True)
class TestNetworkAllowance:
    """Explicit loopback allowlist for local test/demo harnesses ONLY.

    This object is never constructed from operational YAML configuration.
    """

    __test__ = False
    allowed_endpoints: frozenset[tuple[str, int]] = field(default_factory=frozenset)

    def allows(self, host: str, port: int) -> bool:
        return (host.lower().strip("[]"), port) in self.allowed_endpoints


def validate_url_syntax(url: str) -> ParsedURL:
    """Validate URL syntax: HTTP(S) only, no userinfo, valid host and port."""
    if not isinstance(url, str) or not url.strip():
        raise NetworkPolicyError("INVALID_URL", "URL must be a non-empty string")
    if any(ch in url for ch in ("\r", "\n", "\x00")):
        raise NetworkPolicyError("INVALID_URL", "URL contains control characters")

    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise NetworkPolicyError(
            "DISALLOWED_SCHEME", f"Scheme '{scheme}' is not allowed; only http/https"
        )
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise NetworkPolicyError(
            "USERINFO_FORBIDDEN", "URL userinfo credentials are not allowed"
        )
    host = parts.hostname
    if not host:
        raise NetworkPolicyError("INVALID_URL", "URL is missing a hostname")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise NetworkPolicyError("INVALID_URL", f"Invalid port in URL: {exc}") from exc
    if not (1 <= port <= 65535):
        raise NetworkPolicyError("INVALID_URL", f"Port out of range: {port}")

    return ParsedURL(scheme=scheme, host=host.lower(), port=port, raw_url=url.strip())


def is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> tuple[bool, str | None]:
    """Return (True, reason_code) if IP belongs to a forbidden non-public range."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return is_blocked_ip(ip_obj.ipv4_mapped)

    if ip_obj in METADATA_IPS:
        return True, "BLOCKED_METADATA_IP"
    if ip_obj.is_unspecified:
        return True, "BLOCKED_UNSPECIFIED_IP"
    if ip_obj.is_loopback:
        return True, "BLOCKED_LOOPBACK_IP"
    if ip_obj.is_link_local:
        return True, "BLOCKED_LINK_LOCAL_IP"
    if ip_obj.is_multicast:
        return True, "BLOCKED_MULTICAST_IP"
    if ip_obj.is_private:
        return True, "BLOCKED_PRIVATE_IP"
    if ip_obj.is_reserved:
        return True, "BLOCKED_RESERVED_IP"
    return False, None


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    clean = host.strip("[]")
    try:
        return ipaddress.ip_address(clean)
    except ValueError:
        return None


def resolve_host_ips(host: str, port: int) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Resolve hostname to IP addresses via system resolver."""
    ip_lit = _parse_ip_literal(host)
    if ip_lit is not None:
        return [ip_lit]
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise NetworkPolicyError("DNS_RESOLUTION_FAILED", f"DNS lookup failed for {host}: {exc}") from exc
    result: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    seen: set[str] = set()
    for info in infos:
        addr = info[4][0]
        if addr in seen:
            continue
        seen.add(addr)
        try:
            result.append(ipaddress.ip_address(addr))
        except ValueError:
            continue
    if not result:
        raise NetworkPolicyError("DNS_RESOLUTION_FAILED", f"No IP addresses resolved for {host}")
    return result


def host_matches_allowlist(host: str, allowed_hosts: set[str] | frozenset[str] | tuple[str, ...]) -> bool:
    h = host.lower().strip("[]")
    for pattern in allowed_hosts:
        p = pattern.lower().strip("[]")
        if not p:
            continue
        if p.startswith("*."):
            suffix = p[1:]
            if h.endswith(suffix) and h != suffix[1:]:
                return True
        elif h == p:
            return True
    return False


def load_test_allowance_from_env(
    env_var: str = "WEB_DEFACE_TEST_ALLOW_ENDPOINTS",
) -> TestNetworkAllowance | None:
    """Build a loopback-only TestNetworkAllowance from an explicit test env var.

    Strictly accepts ONLY literal loopback endpoints (`127.0.0.1:PORT` or `[::1]:PORT`).
    Never reads from operational YAML configuration; rejects non-loopback hosts,
    wildcards, or malformed ports.
    """
    import os

    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    endpoints: set[tuple[str, int]] = set()
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        if item.startswith("["):
            if "]:" not in item:
                raise NetworkPolicyError(
                    "INVALID_TEST_ALLOWANCE", f"Invalid IPv6 endpoint: {item!r}"
                )
            host_part, port_part = item[1:].split("]:", 1)
        else:
            if ":" not in item:
                raise NetworkPolicyError(
                    "INVALID_TEST_ALLOWANCE", f"Endpoint must include port: {item!r}"
                )
            host_part, port_part = item.rsplit(":", 1)
        ip_lit = _parse_ip_literal(host_part)
        if ip_lit is None or not ip_lit.is_loopback:
            raise NetworkPolicyError(
                "INVALID_TEST_ALLOWANCE",
                f"Test allowance permits ONLY literal loopback IPs, got {host_part!r}",
            )
        try:
            port = int(port_part)
        except ValueError as exc:
            raise NetworkPolicyError(
                "INVALID_TEST_ALLOWANCE", f"Invalid port in test allowance: {port_part!r}"
            ) from exc
        if not (1 <= port <= 65535):
            raise NetworkPolicyError(
                "INVALID_TEST_ALLOWANCE", f"Port out of range in test allowance: {port}"
            )
        endpoints.add((str(ip_lit), port))
    return TestNetworkAllowance(allowed_endpoints=frozenset(endpoints)) if endpoints else None


def validate_url_policy(
    url: str,
    *,
    allowed_hosts: tuple[str, ...] | set[str] | frozenset[str],
    block_private_ips: bool = True,
    test_allowance: TestNetworkAllowance | None = None,
    require_scope: bool = True,
    resolve_dns: bool = True,
) -> ParsedURL:
    """Validate URL against scheme, scope, metadata, and private IP rules."""
    parsed = validate_url_syntax(url)
    host = parsed.host

    if host in METADATA_HOSTNAMES:
        raise NetworkPolicyError(
            "BLOCKED_METADATA_HOST", f"Metadata hostname '{host}' is blocked"
        )

    if test_allowance is not None and test_allowance.allows(host, parsed.port):
        if require_scope and allowed_hosts and not host_matches_allowlist(host, allowed_hosts):
            raise NetworkPolicyError(
                "OUT_OF_SCOPE_HOST",
                f"Host '{host}:{parsed.port}' is outside target scope",
            )
        return parsed

    if require_scope and allowed_hosts and not host_matches_allowlist(host, allowed_hosts):
        raise NetworkPolicyError(
            "OUT_OF_SCOPE_HOST", f"Host '{host}' is outside allowed scope {sorted(allowed_hosts)}"
        )

    if block_private_ips:
        ip_lit = _parse_ip_literal(host)
        if ip_lit is not None:
            blocked, code = is_blocked_ip(ip_lit)
            if blocked and code:
                raise NetworkPolicyError(
                    code, f"IP address {ip_lit} is blocked by policy ({code})"
                )
        elif resolve_dns:
            ips = resolve_host_ips(host, parsed.port)
            for ip_obj in ips:
                blocked, code = is_blocked_ip(ip_obj)
                if blocked and code:
                    raise NetworkPolicyError(
                        code,
                        f"Host '{host}' resolved to blocked IP {ip_obj} ({code})",
                    )

    return parsed


def redact_url(url: str) -> str:
    """Redact userinfo, sensitive query parameters, and fragments for safe logs/reports."""
    try:
        parts = urlsplit(url)
    except Exception:
        return "<invalid-url>"
    netloc = parts.hostname or ""
    if parts.port:
        if ":" in netloc and not netloc.startswith("["):
            netloc = f"[{netloc}]:{parts.port}"
        else:
            netloc = f"{netloc}:{parts.port}"
    elif ":" in netloc and not netloc.startswith("["):
        netloc = f"[{netloc}]"

    redacted_query = ""
    if parts.query:
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        clean_pairs = []
        for k, v in pairs:
            if SENSITIVE_PARAM_PATTERNS.search(k):
                clean_pairs.append((k, "[REDACTED]"))
            elif len(v) > 24:
                clean_pairs.append((k, "[REDACTED_LEN]"))
            else:
                clean_pairs.append((k, v))
        redacted_query = urlencode(clean_pairs)

    return urlunsplit((parts.scheme.lower(), netloc, parts.path, redacted_query, ""))


def redact_text(text: str) -> str:
    """Best-effort redaction of common secret/token/cookie patterns in summaries."""
    if not text:
        return text
    text = re.sub(
        r"(?i)(authorization|cookie|set-cookie|x-api-key)\s*[:=]\s*(?:bearer\s+)?[^\s,;\"']+",
        r"\1=[REDACTED]",
        text,
    )
    text = re.sub(
        r"(?i)\bbearer\s+[^\s,;\"']+",
        "Bearer [REDACTED]",
        text,
    )
    text = re.sub(
        r"(?i)\b(token|secret|password|apikey|api_key|access_token)=[^&\s\"']+",
        r"\1=[REDACTED]",
        text,
    )
    return text
