"""Client-side supply-chain and security header drift detector (Nikiforakis et al., ACM CCS 2012)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from ..network_policy import redact_url
from .base import DetectorContext, SignalFinding

TRACKED_SECURITY_HEADERS: tuple[str, ...] = (
    "content-security-policy",
    "strict-transport-security",
    "x-frame-options",
)

_MAX_AGE_RE = re.compile(r"max-age\s*=\s*(\d+)", re.IGNORECASE)
_XFO_RANK = {"deny": 3, "sameorigin": 2, "allowall": 1}


@dataclass(frozen=True)
class SupplyChainArtifacts:
    inline_script_hashes: tuple[str, ...] = ()
    form_actions: tuple[str, ...] = ()
    script_sri: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SupplyChainDiff:
    added_inline_script_hashes: tuple[str, ...] = ()
    added_form_actions: tuple[str, ...] = ()
    sri_removed_scripts: tuple[str, ...] = ()
    degraded_security_headers: tuple[str, ...] = ()
    findings: list[SignalFinding] = field(default_factory=list)


def _normalize_inline_script(body: str) -> str:
    return " ".join((body or "").split()).strip()


def extract_supply_chain_artifacts(
    html_content: str,
    *,
    base_url: str | None = None,
) -> SupplyChainArtifacts:
    """Extract inline script SHA-256 hashes, form actions, and script SRI bindings."""
    soup = BeautifulSoup(html_content or "", "html.parser")

    inline_hashes: set[str] = set()
    script_sri_map: dict[str, str] = {}
    for tag in soup.find_all("script"):
        src = tag.get("src")
        if src:
            resolved = urljoin(base_url, str(src).strip()) if base_url else str(src).strip()
            red_src = redact_url(resolved)
            integrity = tag.get("integrity")
            if isinstance(integrity, str) and integrity.strip():
                script_sri_map[red_src] = integrity.strip()
        else:
            body = _normalize_inline_script(tag.string if tag.string is not None else tag.get_text())
            if body:
                digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
                inline_hashes.add(digest)

    form_actions: set[str] = set()
    for form in soup.find_all("form"):
        action = form.get("action")
        raw = str(action).strip() if action is not None else ""
        if raw:
            resolved = urljoin(base_url, raw) if base_url else raw
            form_actions.add(redact_url(resolved))

    return SupplyChainArtifacts(
        inline_script_hashes=tuple(sorted(inline_hashes)),
        form_actions=tuple(sorted(form_actions)),
        script_sri=tuple(sorted(script_sri_map.items())),
    )


def extract_security_headers(headers: Mapping[str, Any] | None) -> tuple[tuple[str, str], ...]:
    """Extract normalized tracked security response headers as sorted (name, value) pairs."""
    if not headers:
        return ()
    norm: dict[str, str] = {}
    for k, v in headers.items():
        key = str(k).strip().lower()
        if key in TRACKED_SECURITY_HEADERS and v is not None:
            val = " ".join(str(v).split()).strip()
            if val:
                norm[key] = val
    return tuple(sorted(norm.items()))


def _header_weakened(name: str, before: str, after: str) -> str | None:
    if not after:
        return f"{name}:removed"
    bl = before.lower()
    al = after.lower()
    if name == "content-security-policy":
        for bad_token in ("'unsafe-inline'", "'unsafe-eval'"):
            if bad_token not in bl and bad_token in al:
                return f"{name}:weakened:{bad_token.strip(chr(39))}"
        for wildcard_dir in ("default-src *", "script-src *"):
            if wildcard_dir not in bl and wildcard_dir in al:
                return f"{name}:weakened:wildcard"
        return None
    if name == "strict-transport-security":
        m_before = _MAX_AGE_RE.search(bl)
        m_after = _MAX_AGE_RE.search(al)
        if m_before and m_after:
            age_b = int(m_before.group(1))
            age_a = int(m_after.group(1))
            if age_a < age_b:
                return f"{name}:weakened:max_age_{age_b}_to_{age_a}"
        elif m_before and not m_after:
            return f"{name}:weakened:max_age_removed"
        return None
    if name == "x-frame-options":
        rb = _XFO_RANK.get(bl.strip(), 0)
        ra = _XFO_RANK.get(al.strip(), 0)
        if rb > 0 and (ra == 0 or ra < rb):
            return f"{name}:weakened:{bl.strip()}_to_{al.strip()}"
        return None
    return None


def compare_supply_chain(baseline_snapshot: Any, current_snapshot: Any) -> SupplyChainDiff:
    """Compare supply-chain indicators and security headers between two PageSnapshot objects."""
    base_inline = set(getattr(baseline_snapshot, "inline_script_hashes", ()) or ())
    curr_inline = set(getattr(current_snapshot, "inline_script_hashes", ()) or ())
    # Only flag inline scripts added when at least one snapshot populated the field or baseline had none
    added_inline = tuple(sorted(curr_inline - base_inline)[:30])

    base_forms = set(getattr(baseline_snapshot, "form_actions", ()) or ())
    curr_forms = set(getattr(current_snapshot, "form_actions", ()) or ())
    added_forms = tuple(sorted(curr_forms - base_forms)[:30])

    base_sri = dict(getattr(baseline_snapshot, "script_sri", ()) or ())
    curr_sri = dict(getattr(current_snapshot, "script_sri", ()) or ())
    curr_srcs_redacted = {
        redact_url(str(u)) for u in (getattr(current_snapshot, "script_srcs", ()) or ())
    }
    sri_removed: list[str] = []
    for src, expected_integrity in sorted(base_sri.items()):
        curr_integrity = curr_sri.get(src)
        if curr_integrity == expected_integrity:
            continue
        # Detect removed or altered SRI when the script is still loaded (or when no script_srcs list was recorded)
        if src in curr_sri or src in curr_srcs_redacted or not curr_srcs_redacted:
            sri_removed.append(src)
    sri_removed_t = tuple(sri_removed[:30])

    base_hdrs = dict(getattr(baseline_snapshot, "security_headers", ()) or ())
    curr_hdrs = dict(getattr(current_snapshot, "security_headers", ()) or ())
    degraded: list[str] = []
    for hdr in TRACKED_SECURITY_HEADERS:
        b_val = base_hdrs.get(hdr, "")
        if not b_val:
            continue
        c_val = curr_hdrs.get(hdr, "")
        reason = _header_weakened(hdr, b_val, c_val)
        if reason:
            degraded.append(reason)
    degraded_t = tuple(degraded)

    findings: list[SignalFinding] = []
    if added_inline:
        findings.append(
            SignalFinding(
                detector="supply_chain",
                reason_code="INLINE_SCRIPT_ADDED",
                severity="HIGH",
                score=float(len(added_inline)),
                detail=f"{len(added_inline)} new inline script hash(es) detected",
                metadata={"hashes": list(added_inline[:10])},
            )
        )
    if added_forms:
        findings.append(
            SignalFinding(
                detector="supply_chain",
                reason_code="FORM_ACTION_CHANGED",
                severity="HIGH",
                score=float(len(added_forms)),
                detail=f"{len(added_forms)} new or modified form action target(s) detected",
                metadata={"form_actions": list(added_forms[:10])},
            )
        )
    if sri_removed_t:
        findings.append(
            SignalFinding(
                detector="supply_chain",
                reason_code="SCRIPT_SRI_REMOVED",
                severity="HIGH",
                score=float(len(sri_removed_t)),
                detail=f"Subresource Integrity removed or altered on {len(sri_removed_t)} script(s)",
                metadata={"scripts": list(sri_removed_t[:10])},
            )
        )
    if degraded_t:
        findings.append(
            SignalFinding(
                detector="supply_chain",
                reason_code="SECURITY_HEADER_DEGRADED",
                severity="MEDIUM",
                score=float(len(degraded_t)),
                detail=f"Security header degradation: {', '.join(degraded_t)}",
                metadata={"headers": list(degraded_t)},
            )
        )

    return SupplyChainDiff(
        added_inline_script_hashes=added_inline,
        added_form_actions=added_forms,
        sri_removed_scripts=sri_removed_t,
        degraded_security_headers=degraded_t,
        findings=findings,
    )


class SupplyChainDetector:
    """SignalDetector wrapper exposing client-side supply-chain checks via DetectorRegistry."""

    name = "supply_chain"

    def detect(self, ctx: DetectorContext) -> list[SignalFinding]:
        return compare_supply_chain(ctx.baseline_snapshot, ctx.current_snapshot).findings
