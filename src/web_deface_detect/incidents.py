"""Incident lifecycle management with persistent deduplication and strict recovery hysteresis.

Guarantees:
- Separate incident kinds: CONTENT, AVAILABILITY, POLICY.
- Deterministic dedup_key (target_id, incident_kind, stable_signature) with NO timestamps/clocks/UUIDs.
- OPEN emitted once per incident.
- UPDATE emitted when severity escalates OR material signature changes at HIGH severity (A -> B -> B emits 1 UPDATE).
- RECOVERED emitted once ONLY after N consecutive fully clean valid UNCHANGED scans
  (same baseline_id, complete evidence, no disagreement). ANY non-clean verdict resets the streak.
- Runs inside caller's MonitorStore transaction when called within one.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

from .decision import DecisionResult
from .storage import MonitorStore, utc_now_iso

SEVERITY_RANK = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}

HIGH_RISK_REVIEW_REASONS = frozenset(
    {
        "SUSPICIOUS_IFRAME_ADDED",
        "SUSPICIOUS_LINK_ADDED",
        "NEW_SCRIPT_SRC_ADDED",
        "IMPORTANT_LINK_CHANGED",
        "INLINE_SCRIPT_ADDED",
        "FORM_ACTION_CHANGED",
        "SCRIPT_SRI_REMOVED",
        "MASK_AREA_CAP_EXCEEDED",
        "DEFACEMENT_KEYWORD_IN_ADDED_TEXT",
        "RECAPTURE_FAILED",
        "RECAPTURE_DISAGREEMENT",
    }
)

INCOMPLETE_OR_CONFLICT_REASONS = frozenset(
    {
        "BELOW_FOLD_UNCHECKED",
        "FULL_PAGE_IMAGE_CAP_EXCEEDED",
        "FULL_PAGE_TRUNCATED",
        "RECAPTURE_DISAGREEMENT",
        "RECAPTURE_FAILED",
    }
)


@dataclass(frozen=True)
class IncidentTransition:
    action: str  # OPEN | UPDATE | RECOVERED
    incident: dict[str, Any]


def build_dedup_key(target_id: str, incident_kind: str, stable_signature: str) -> str:
    raw = f"{target_id}|{incident_kind}|{stable_signature}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _classify_incident_kind(decision: DecisionResult) -> str | None:
    if decision.capture_status == "POLICY_BLOCKED":
        return "POLICY"
    if decision.capture_status != "OK":
        return "AVAILABILITY"
    if decision.content_verdict == "SUSPECTED_DEFACEMENT":
        return "CONTENT"
    if decision.content_verdict == "REVIEW" and any(
        r in HIGH_RISK_REVIEW_REASONS for r in decision.reason_codes
    ):
        return "CONTENT"
    return None


def _evidence_list(evidence_paths: dict[str, str | None]) -> list[str]:
    return [p for p in evidence_paths.values() if p]


def _is_eligible_clean_for_content(inc: dict[str, Any], decision: DecisionResult) -> bool:
    if decision.capture_status != "OK" or decision.content_verdict != "UNCHANGED":
        return False
    if any(r in INCOMPLETE_OR_CONFLICT_REASONS for r in decision.reason_codes):
        return False
    inc_bl = inc.get("baseline_id")
    if inc_bl and decision.baseline_id and inc_bl != decision.baseline_id:
        return False
    if inc_bl and not decision.baseline_id:
        return False
    return True


def process_incident_state(
    *,
    store: MonitorStore,
    target_id: str,
    scan_id: str,
    decision: DecisionResult,
    evidence_paths: dict[str, str | None],
    recovery_consecutive_clean: int = 2,
) -> tuple[str | None, list[IncidentTransition]]:
    """Apply decision to persisted incident state and return (active_incident_id, transitions)."""
    transitions: list[IncidentTransition] = []
    now = utc_now_iso()
    ev_list = _evidence_list(evidence_paths)

    with store.transaction():
        open_content = store.get_open_incidents(target_id, "CONTENT")
        open_avail = store.get_open_incidents(target_id, "AVAILABILITY")
        open_policy = store.get_open_incidents(target_id, "POLICY")

        kind = _classify_incident_kind(decision)

        # Case 1: Clean valid scan (OK + UNCHANGED with complete evidence & matching baseline)
        if decision.capture_status == "OK" and decision.content_verdict == "UNCHANGED":
            primary_id: str | None = None
            for inc in (*open_content, *open_avail, *open_policy):
                if inc["incident_kind"] == "CONTENT" and not _is_eligible_clean_for_content(inc, decision):
                    inc["consecutive_clean_count"] = 0
                    inc["updated_at_utc"] = now
                    inc["last_scan_id"] = scan_id
                    store.update_incident(inc)
                    if primary_id is None:
                        primary_id = inc["incident_id"]
                    continue

                inc["consecutive_clean_count"] = int(inc["consecutive_clean_count"]) + 1
                inc["updated_at_utc"] = now
                inc["last_scan_id"] = scan_id
                if (
                    inc["consecutive_clean_count"] >= recovery_consecutive_clean
                    and not inc["recovered_event_emitted"]
                ):
                    inc["status"] = "RECOVERED"
                    inc["recovered_at_utc"] = now
                    inc["recovered_event_emitted"] = True
                    store.update_incident(inc)
                    transitions.append(IncidentTransition(action="RECOVERED", incident=dict(inc)))
                else:
                    store.update_incident(inc)
                    if primary_id is None:
                        primary_id = inc["incident_id"]
            return primary_id, transitions

        # Case 2: Non-OK capture (503, timeout, TLS, WAF 200, POLICY_BLOCKED)
        if decision.capture_status != "OK":
            # Never close CONTENT incidents on failed/inconclusive captures; reset clean streak.
            for cinc in open_content:
                cinc["consecutive_clean_count"] = 0
                cinc["updated_at_utc"] = now
                cinc["evidence_paths"] = list(dict.fromkeys([*cinc["evidence_paths"], *ev_list]))
                store.update_incident(cinc)

            inc_kind = "POLICY" if decision.capture_status == "POLICY_BLOCKED" else "AVAILABILITY"
            other_pool = open_avail if inc_kind == "POLICY" else open_policy
            for oinc in other_pool:
                oinc["consecutive_clean_count"] = 0
                oinc["updated_at_utc"] = now
                store.update_incident(oinc)

            sig = decision.stable_change_signature or decision.capture_status
            dedup_key = build_dedup_key(target_id, inc_kind, sig)
            existing_pool = open_policy if inc_kind == "POLICY" else open_avail

            for inc in existing_pool:
                if inc["dedup_key"] == dedup_key:
                    inc["consecutive_clean_count"] = 0
                    inc["updated_at_utc"] = now
                    inc["last_scan_id"] = scan_id
                    inc["evidence_paths"] = list(dict.fromkeys([*inc["evidence_paths"], *ev_list]))
                    store.update_incident(inc)
                    return inc["incident_id"], transitions

            new_inc = {
                "incident_id": f"inc_{uuid.uuid4().hex[:12]}",
                "target_id": target_id,
                "incident_kind": inc_kind,
                "dedup_key": dedup_key,
                "status": "OPEN",
                "severity": decision.severity if decision.severity != "NONE" else "MEDIUM",
                "opened_at_utc": now,
                "updated_at_utc": now,
                "recovered_at_utc": None,
                "consecutive_clean_count": 0,
                "last_signature": sig,
                "last_reason_codes": list(decision.reason_codes),
                "last_scan_id": scan_id,
                "evidence_paths": ev_list,
                "open_event_emitted": True,
                "recovered_event_emitted": False,
                "baseline_id": decision.baseline_id,
            }
            store.insert_incident(new_inc)
            transitions.append(IncidentTransition(action="OPEN", incident=dict(new_inc)))
            return new_inc["incident_id"], transitions

        # Case 3: OK capture with non-UNCHANGED content verdict
        # (CHANGED, REVIEW, NEEDS_BASELINE, INCONCLUSIVE, SUSPECTED_DEFACEMENT)
        # ALWAYS reset consecutive_clean_count on open CONTENT incidents!
        for cinc in open_content:
            if kind != "CONTENT":
                cinc["consecutive_clean_count"] = 0
                cinc["updated_at_utc"] = now
                cinc["last_scan_id"] = scan_id
                cinc["evidence_paths"] = list(dict.fromkeys([*cinc["evidence_paths"], *ev_list]))
                store.update_incident(cinc)

        # AVAILABILITY / POLICY incidents track OK HTTP availability independently
        for ainc in (*open_avail, *open_policy):
            ainc["consecutive_clean_count"] = int(ainc["consecutive_clean_count"]) + 1
            ainc["updated_at_utc"] = now
            ainc["last_scan_id"] = scan_id
            if (
                ainc["consecutive_clean_count"] >= recovery_consecutive_clean
                and not ainc["recovered_event_emitted"]
            ):
                ainc["status"] = "RECOVERED"
                ainc["recovered_at_utc"] = now
                ainc["recovered_event_emitted"] = True
                store.update_incident(ainc)
                transitions.append(IncidentTransition(action="RECOVERED", incident=dict(ainc)))
            else:
                store.update_incident(ainc)

        if kind != "CONTENT":
            return (open_content[0]["incident_id"] if open_content else None), transitions

        sig = decision.stable_change_signature or decision.content_verdict
        dedup_key = build_dedup_key(target_id, "CONTENT", sig)

        if open_content:
            inc = open_content[0]
            prev_rank = SEVERITY_RANK.get(inc["severity"], 0)
            curr_rank = SEVERITY_RANK.get(decision.severity, 0)
            inc["consecutive_clean_count"] = 0
            inc["updated_at_utc"] = now
            inc["last_scan_id"] = scan_id
            inc["evidence_paths"] = list(dict.fromkeys([*inc["evidence_paths"], *ev_list]))

            escalated = curr_rank > prev_rank
            material_change = (
                bool(sig)
                and sig != inc.get("last_signature")
                and (
                    decision.content_verdict == "SUSPECTED_DEFACEMENT"
                    or curr_rank >= prev_rank
                )
            )
            if escalated or material_change:
                inc["severity"] = decision.severity if escalated else inc["severity"]
                inc["last_signature"] = sig
                inc["last_reason_codes"] = list(decision.reason_codes)
                inc["baseline_id"] = decision.baseline_id or inc.get("baseline_id")
                store.update_incident(inc)
                transitions.append(IncidentTransition(action="UPDATE", incident=dict(inc)))
            else:
                store.update_incident(inc)
            return inc["incident_id"], transitions

        new_inc = {
            "incident_id": f"inc_{uuid.uuid4().hex[:12]}",
            "target_id": target_id,
            "incident_kind": "CONTENT",
            "dedup_key": dedup_key,
            "status": "OPEN",
            "severity": decision.severity if decision.severity != "NONE" else "MEDIUM",
            "opened_at_utc": now,
            "updated_at_utc": now,
            "recovered_at_utc": None,
            "consecutive_clean_count": 0,
            "last_signature": sig,
            "last_reason_codes": list(decision.reason_codes),
            "last_scan_id": scan_id,
            "evidence_paths": ev_list,
            "open_event_emitted": True,
            "recovered_event_emitted": False,
            "baseline_id": decision.baseline_id,
        }
        store.insert_incident(new_inc)
        transitions.append(IncidentTransition(action="OPEN", incident=dict(new_inc)))
        return new_inc["incident_id"], transitions
