"""Rule-based decision engine implementing the P2 contract.

Separates capture_status, content_verdict, ml_status, and incident state.
ML never raises or lowers content verdicts while observation-only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from .compare import DiffMetrics
from .config import ThresholdsConfig


@dataclass(frozen=True)
class DecisionResult:
    capture_status: str
    content_verdict: str  # NEEDS_BASELINE | UNCHANGED | CHANGED | REVIEW | SUSPECTED_DEFACEMENT | INCONCLUSIVE
    ml_status: str
    reason_codes: list[str]
    scores: dict[str, Any]
    thresholds: dict[str, Any]
    rules_version: str
    baseline_id: str | None
    needs_recapture: bool = False
    stable_change_signature: str | None = None
    severity: str = "NONE"  # NONE | LOW | MEDIUM | HIGH
    metadata: dict[str, Any] = field(default_factory=dict)


def _thresholds_snapshot(th: ThresholdsConfig) -> dict[str, Any]:
    return {
        "rules_version": th.rules_version,
        "ssim_unchanged_min": th.ssim_unchanged_min,
        "ssim_major_change_max": th.ssim_major_change_max,
        "ssim_below_fold_review_max": th.ssim_below_fold_review_max,
        "phash_unchanged_max": th.phash_unchanged_max,
        "phash_major_change_min": th.phash_major_change_min,
        "changed_pixel_unchanged_max": th.changed_pixel_unchanged_max,
        "changed_pixel_major_min": th.changed_pixel_major_min,
        "text_similarity_unchanged_min": th.text_similarity_unchanged_min,
        "text_similarity_major_max": th.text_similarity_major_max,
        "dom_similarity_unchanged_min": th.dom_similarity_unchanged_min,
        "dom_similarity_major_max": th.dom_similarity_major_max,
        "note": th.note,
    }


def compute_stable_signature(verdict: str, reason_codes: list[str], metrics: DiffMetrics | None) -> str:
    """Build deterministic dedup signature without timestamps, IDs, or dynamic clocks."""
    parts = [verdict, *sorted(r for r in reason_codes if not r.startswith("ML_"))]
    if metrics is not None:
        if metrics.added_iframes:
            parts.extend(f"iframe:{x}" for x in metrics.added_iframes[:5])
        if metrics.added_external_links:
            parts.extend(f"ext:{x}" for x in metrics.added_external_links[:5])
        if metrics.added_scripts:
            parts.extend(f"script:{x}" for x in metrics.added_scripts[:5])
        if metrics.important_links_changed:
            parts.extend(f"implink:{x}" for x in metrics.important_links_changed[:5])
        if metrics.added_inline_script_hashes:
            parts.extend(f"inlinescript:{x}" for x in metrics.added_inline_script_hashes[:5])
        if metrics.added_form_actions:
            parts.extend(f"formaction:{x}" for x in metrics.added_form_actions[:5])
        if metrics.sri_removed_scripts:
            parts.extend(f"sriremoved:{x}" for x in metrics.sri_removed_scripts[:5])
        if metrics.title_changed:
            parts.append(f"title:{metrics.diff_summary.get('title_after', '')[:80]}")
    raw = "|".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def decide_non_ok_capture(
    *,
    capture_status: str,
    capture_reason_codes: list[str],
    ml_status: str,
    thresholds: ThresholdsConfig,
    baseline_id: str | None,
) -> DecisionResult:
    """Map failed/blocked/inconclusive captures to INCONCLUSIVE content verdict."""
    reasons = list(capture_reason_codes)
    if capture_status == "POLICY_BLOCKED" and "OUT_OF_SCOPE_REDIRECT" not in reasons:
        reasons.append("POLICY_VIOLATION")
    return DecisionResult(
        capture_status=capture_status,
        content_verdict="INCONCLUSIVE",
        ml_status=ml_status,
        reason_codes=reasons,
        scores={},
        thresholds=_thresholds_snapshot(thresholds),
        rules_version=thresholds.rules_version,
        baseline_id=baseline_id,
        severity="MEDIUM" if capture_status in {"POLICY_BLOCKED", "HTTP_5XX", "TLS_ERROR"} else "LOW",
        stable_change_signature=hashlib.sha256(
            f"{capture_status}|{'|'.join(sorted(reasons))}".encode("utf-8")
        ).hexdigest()[:16],
    )


def decide_needs_baseline(
    *,
    capture_status: str,
    ml_status: str,
    thresholds: ThresholdsConfig,
    incompatible_profile: bool = False,
) -> DecisionResult:
    reason = "BASELINE_RENDER_PROFILE_MISMATCH" if incompatible_profile else "NO_APPROVED_BASELINE"
    return DecisionResult(
        capture_status=capture_status,
        content_verdict="NEEDS_BASELINE",
        ml_status=ml_status,
        reason_codes=[reason],
        scores={},
        thresholds=_thresholds_snapshot(thresholds),
        rules_version=thresholds.rules_version,
        baseline_id=None,
        severity="NONE",
    )


def evaluate_diff(
    *,
    metrics: DiffMetrics,
    thresholds: ThresholdsConfig,
    baseline_id: str,
    ml_status: str,
    ml_reason_codes: list[str] | None = None,
    capture_status: str = "OK",
    is_recapture_confirmation: bool = False,
) -> DecisionResult:
    """Evaluate baseline-vs-current diff metrics under the P2 rule contract."""
    reasons: list[str] = []

    if metrics.mask_cap_exceeded:
        reasons.append("MASK_AREA_CAP_EXCEEDED")

    # Detect visual/content/structural/supply-chain signals
    visual_major = (
        metrics.viewport_ssim <= thresholds.ssim_major_change_max
        or metrics.phash_distance >= thresholds.phash_major_change_min
        or metrics.changed_pixel_ratio >= thresholds.changed_pixel_major_min
    )
    visual_minor = (
        metrics.viewport_ssim < thresholds.ssim_unchanged_min
        or metrics.phash_distance > thresholds.phash_unchanged_max
        or metrics.changed_pixel_ratio > thresholds.changed_pixel_unchanged_max
    )
    text_major = (
        metrics.text_similarity <= thresholds.text_similarity_major_max
        or metrics.main_text_similarity <= thresholds.text_similarity_major_max
    )
    text_minor = (
        metrics.text_similarity < thresholds.text_similarity_unchanged_min
        or metrics.main_text_similarity < thresholds.text_similarity_unchanged_min
    )
    dom_major = metrics.dom_similarity <= thresholds.dom_similarity_major_max
    dom_minor = metrics.dom_similarity < thresholds.dom_similarity_unchanged_min
    below_fold_changed = metrics.below_fold_change_detected or (
        metrics.below_fold_ssim is not None
        and metrics.below_fold_ssim < thresholds.ssim_below_fold_review_max
    )
    missing_coverage = list(dict.fromkeys(metrics.missing_coverage_reasons))

    supply_chain_reasons: list[str] = []
    if metrics.added_iframes:
        supply_chain_reasons.append("SUSPICIOUS_IFRAME_ADDED")
    if metrics.added_external_links:
        supply_chain_reasons.append("SUSPICIOUS_LINK_ADDED")
    if metrics.added_scripts:
        supply_chain_reasons.append("NEW_SCRIPT_SRC_ADDED")
    if metrics.important_links_changed:
        supply_chain_reasons.append("IMPORTANT_LINK_CHANGED")
    if metrics.added_inline_script_hashes:
        supply_chain_reasons.append("INLINE_SCRIPT_ADDED")
    if metrics.added_form_actions:
        supply_chain_reasons.append("FORM_ACTION_CHANGED")
    if metrics.sri_removed_scripts:
        supply_chain_reasons.append("SCRIPT_SRI_REMOVED")
    if metrics.degraded_security_headers:
        supply_chain_reasons.append("SECURITY_HEADER_DEGRADED")

    plugin_info_reasons: list[str] = []
    for finding in metrics.plugin_findings:
        if finding.severity in {"HIGH", "MEDIUM"}:
            if finding.reason_code not in supply_chain_reasons:
                supply_chain_reasons.append(finding.reason_code)
        elif finding.reason_code not in plugin_info_reasons and finding.reason_code not in supply_chain_reasons:
            plugin_info_reasons.append(finding.reason_code)

    if metrics.title_changed:
        reasons.append("TITLE_CHANGED")
    if visual_major:
        reasons.append("VISUAL_MAJOR_CHANGE")
    elif visual_minor:
        reasons.append("VISUAL_MINOR_CHANGE")
    if text_major:
        reasons.append("MAIN_CONTENT_MAJOR_CHANGE")
    elif text_minor:
        reasons.append("TEXT_CONTENT_CHANGED")
    if dom_major:
        reasons.append("DOM_STRUCTURE_MAJOR_CHANGE")
    elif dom_minor:
        reasons.append("DOM_STRUCTURE_CHANGED")
    if below_fold_changed:
        reasons.append("BELOW_FOLD_CHANGE")
    if metrics.defacement_keyword_hits_added:
        reasons.append("DEFACEMENT_KEYWORD_IN_ADDED_TEXT")
    reasons.extend(supply_chain_reasons)
    reasons.extend(r for r in plugin_info_reasons if r not in reasons)
    reasons.extend(r for r in missing_coverage if r not in reasons)

    # Pure UNCHANGED check (requires full coverage & zero changes on main/text/links/below-fold)
    has_any_change = (
        visual_minor
        or text_major
        or text_minor
        or dom_major
        or dom_minor
        or metrics.title_changed
        or below_fold_changed
        or bool(supply_chain_reasons)
        or bool(plugin_info_reasons)
        or metrics.mask_cap_exceeded
        or bool(missing_coverage)
    )
    if not has_any_change:
        all_reasons = ["MATCHES_BASELINE"]
        if ml_reason_codes:
            all_reasons.extend(ml_reason_codes)
        return DecisionResult(
            capture_status=capture_status,
            content_verdict="UNCHANGED",
            ml_status=ml_status,
            reason_codes=all_reasons,
            scores=metrics.to_scores_dict(),
            thresholds=_thresholds_snapshot(thresholds),
            rules_version=thresholds.rules_version,
            baseline_id=baseline_id,
            severity="NONE",
        )

    # Multi-signal takeover candidate:
    # Requires visual major + main/text major + (title changed OR dom major OR defacement keyword).
    # Single signal (e.g. dark theme, banner swap, or article text mentioning defacement)
    # MUST NOT trigger SUSPECTED_DEFACEMENT.
    multi_signal_takeover = (
        visual_major
        and text_major
        and (metrics.title_changed or dom_major or bool(metrics.defacement_keyword_hits_added))
    )

    if multi_signal_takeover:
        if thresholds.recapture_confirm and not is_recapture_confirmation:
            return DecisionResult(
                capture_status=capture_status,
                content_verdict="REVIEW",
                ml_status=ml_status,
                reason_codes=[*reasons, "RECAPTURE_CONFIRMATION_REQUIRED"],
                scores=metrics.to_scores_dict(),
                thresholds=_thresholds_snapshot(thresholds),
                rules_version=thresholds.rules_version,
                baseline_id=baseline_id,
                needs_recapture=True,
                severity="HIGH",
                stable_change_signature=compute_stable_signature(
                    "SUSPECTED_DEFACEMENT", reasons, metrics
                ),
            )
        final_reasons = [*reasons, "MULTI_SIGNAL_TAKEOVER_CONFIRMED"]
        if ml_reason_codes:
            final_reasons.extend(ml_reason_codes)
        return DecisionResult(
            capture_status=capture_status,
            content_verdict="SUSPECTED_DEFACEMENT",
            ml_status=ml_status,
            reason_codes=final_reasons,
            scores=metrics.to_scores_dict(),
            thresholds=_thresholds_snapshot(thresholds),
            rules_version=thresholds.rules_version,
            baseline_id=baseline_id,
            severity="HIGH",
            stable_change_signature=compute_stable_signature(
                "SUSPECTED_DEFACEMENT", reasons, metrics
            ),
        )

    # Missing mandatory coverage (e.g. below-the-fold image dropped/truncated)
    # MUST NOT be reported as UNCHANGED.
    if missing_coverage and not supply_chain_reasons:
        if ml_reason_codes:
            reasons.extend(ml_reason_codes)
        verdict = "REVIEW" if (visual_minor or text_major or text_minor or dom_major or metrics.title_changed) else "INCONCLUSIVE"
        return DecisionResult(
            capture_status=capture_status,
            content_verdict=verdict,
            ml_status=ml_status,
            reason_codes=reasons,
            scores=metrics.to_scores_dict(),
            thresholds=_thresholds_snapshot(thresholds),
            rules_version=thresholds.rules_version,
            baseline_id=baseline_id,
            severity="MEDIUM" if verdict == "REVIEW" else "LOW",
            stable_change_signature=compute_stable_signature(verdict, reasons, metrics),
        )

    # Suspicious external links / iframes / scripts / important links / below-fold changes => at least REVIEW
    if supply_chain_reasons or metrics.mask_cap_exceeded or below_fold_changed:
        if ml_reason_codes:
            reasons.extend(ml_reason_codes)
        return DecisionResult(
            capture_status=capture_status,
            content_verdict="REVIEW",
            ml_status=ml_status,
            reason_codes=reasons,
            scores=metrics.to_scores_dict(),
            thresholds=_thresholds_snapshot(thresholds),
            rules_version=thresholds.rules_version,
            baseline_id=baseline_id,
            severity="MEDIUM",
            stable_change_signature=compute_stable_signature("REVIEW", reasons, metrics),
        )

    # Single-signal visual/banner/theme change or article mentioning defacement keywords
    verdict = "REVIEW" if (metrics.defacement_keyword_hits_added or metrics.title_changed) else "CHANGED"
    if ml_reason_codes:
        reasons.extend(ml_reason_codes)
    return DecisionResult(
        capture_status=capture_status,
        content_verdict=verdict,
        ml_status=ml_status,
        reason_codes=reasons,
        scores=metrics.to_scores_dict(),
        thresholds=_thresholds_snapshot(thresholds),
        rules_version=thresholds.rules_version,
        baseline_id=baseline_id,
        severity="LOW",
        stable_change_signature=compute_stable_signature(verdict, reasons, metrics),
    )
