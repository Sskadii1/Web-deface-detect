"""Runtime lifecycle event evaluation and valid monitoring-window site-day accounting.

Distinct from simulated incident metrics in eval_harness.py: consumes real runtime
incident lifecycle events (OPEN / UPDATE / RECOVERED) produced by MonitorEngine.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def load_jsonl_events(path: str | Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON event records from disk."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Events JSONL file not found: {p}")
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{p}:{line_no} expected JSON object")
        records.append(obj)
    return records


def _parse_utc(ts: Any, field_name: str) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError(f"{field_name} must be a non-empty timezone-aware ISO-8601 string")
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp in {field_name}: {ts!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} requires explicit timezone information: {ts!r}")
    return dt.astimezone(timezone.utc)


def _merge_intervals(intervals: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[datetime, datetime]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _subtract_intervals(
    base: list[tuple[datetime, datetime]],
    gaps: list[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    if not gaps:
        return list(base)
    merged_gaps = _merge_intervals(gaps)
    result: list[tuple[datetime, datetime]] = []
    for b_start, b_end in base:
        cur_start = b_start
        for g_start, g_end in merged_gaps:
            if g_end <= cur_start:
                continue
            if g_start >= b_end:
                break
            if g_start > cur_start:
                result.append((cur_start, g_start))
            cur_start = max(cur_start, g_end)
            if cur_start >= b_end:
                break
        if cur_start < b_end:
            result.append((cur_start, b_end))
    return result


def compute_valid_site_days(
    monitoring_windows: list[dict[str, Any]] | None,
    *,
    outage_windows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute valid monitored site-days from interval unions per site minus outage windows."""
    return monitoring_exposure(monitoring_windows, outage_windows=outage_windows)[0]


def monitoring_exposure(
    monitoring_windows: list[dict[str, Any]] | None,
    *,
    outage_windows: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[tuple[datetime, datetime]]]]:
    """Use the same half-open UTC intervals for event validation and exposure."""
    intervals: dict[str, list[tuple[datetime, datetime]]] = {}
    if not monitoring_windows:
        return {
            "available": False,
            "reason": "MISSING_MONITORING_WINDOWS",
            "valid_site_days": None,
            "per_site_days": {},
            "site_count": 0,
        }, intervals

    by_site: dict[str, list[tuple[datetime, datetime]]] = {}
    for idx, win in enumerate(monitoring_windows):
        if not isinstance(win, dict):
            raise ValueError(f"monitoring_windows[{idx}] must be a mapping")
        site = win.get("site_id")
        if not isinstance(site, str) or not site.strip():
            raise ValueError(f"monitoring_windows[{idx}] missing valid site_id")
        start = _parse_utc(win.get("start_utc"), f"monitoring_windows[{idx}].start_utc")
        end = _parse_utc(win.get("end_utc"), f"monitoring_windows[{idx}].end_utc")
        if end <= start:
            raise ValueError(f"monitoring_windows[{idx}] end_utc must be after start_utc")
        by_site.setdefault(site.strip(), []).append((start, end))

    gaps_by_site: dict[str, list[tuple[datetime, datetime]]] = {}
    for idx, gap in enumerate(outage_windows or ()):
        if not isinstance(gap, dict):
            raise ValueError(f"outage_windows[{idx}] must be a mapping")
        site = gap.get("site_id")
        if not isinstance(site, str) or not site.strip():
            raise ValueError(f"outage_windows[{idx}] missing valid site_id")
        start = _parse_utc(gap.get("start_utc"), f"outage_windows[{idx}].start_utc")
        end = _parse_utc(gap.get("end_utc"), f"outage_windows[{idx}].end_utc")
        if end <= start:
            raise ValueError(f"outage_windows[{idx}] end_utc must be after start_utc")
        gaps_by_site.setdefault(site.strip(), []).append((start, end))

    per_site_days: dict[str, float] = {}
    total_seconds = 0.0
    for site in sorted(by_site.keys()):
        merged = _merge_intervals(by_site[site])
        effective = _subtract_intervals(merged, gaps_by_site.get(site, []))
        intervals[site] = effective
        secs = sum((end - start).total_seconds() for start, end in effective)
        per_site_days[site] = round(secs / 86400.0, 6)
        total_seconds += secs

    if total_seconds <= 0.0:
        return {
            "available": False,
            "reason": "NO_VALID_MONITORING_TIME_REMAINING",
            "valid_site_days": None,
            "per_site_days": per_site_days,
            "site_count": len(per_site_days),
        }, intervals

    return {
        "available": True,
        "reason": None,
        "valid_site_days": total_seconds / 86400.0,
        "per_site_days": per_site_days,
        "site_count": len(per_site_days),
    }, intervals


def _gt_observability(
    start_dt: datetime,
    end_dt: datetime | None,
    site_intervals: list[tuple[datetime, datetime]],
) -> str:
    """Classify a ground-truth incident as 'observed', 'partial', or 'unobserved' relative to [start, end) windows."""
    if not site_intervals:
        return "unobserved"
    if end_dt is None:
        # Open-ended incident: observed if any monitoring interval ends strictly after start_dt
        has_after = any(iv_end > start_dt for _, iv_end in site_intervals)
        if not has_after:
            return "unobserved"
        covers_start = any(iv_start <= start_dt < iv_end for iv_start, iv_end in site_intervals)
        return "observed" if covers_start else "partial"

    # Zero-length incident instant [t, t]
    if end_dt == start_dt:
        return "observed" if any(iv_start <= start_dt < iv_end for iv_start, iv_end in site_intervals) else "unobserved"

    total_sec = (end_dt - start_dt).total_seconds()
    covered_sec = 0.0
    for iv_start, iv_end in site_intervals:
        lo = max(start_dt, iv_start)
        hi = min(end_dt, iv_end)
        if hi > lo:
            covered_sec += (hi - lo).total_seconds()
    if covered_sec <= 0.0:
        return "unobserved"
    if covered_sec >= total_sec - 1e-9:
        return "observed"
    return "partial"


def evaluate_runtime_lifecycle(
    events: list[dict[str, Any]],
    *,
    ground_truth_incidents: list[dict[str, Any]] | None = None,
    monitoring_windows: list[dict[str, Any]] | None = None,
    outage_windows: list[dict[str, Any]] | None = None,
    event_attributions: dict[str, str] | None = None,
    incident_kind: str = "CONTENT",
) -> dict[str, Any]:
    """Evaluate real runtime incident lifecycle events (OPEN / UPDATE / RECOVERED).

    Interval conventions:
    - Monitoring and outage windows are half-open UTC intervals [start_utc, end_utc).
    - Ground-truth incidents are inclusive UTC intervals [started_at_utc, ended_at_utc]
      (or open-ended when ended_at_utc is omitted/None).
    - Deduplicates unique OPEN alerts by (site_id, incident_id, event_id); conflicting reuse fails.
    - UPDATE events never count as new OPEN alerts.
    - Re-opening after RECOVERED counts as a new OPEN alert.
    - Overlapping ground-truth incidents require explicit attribution evidence (via
      `event_attributions` mapping event_id -> gt_incident_id or per-event `attributed_incident_id`).
    - Pre-incident OPEN alerts (before ground-truth started_at_utc) strictly count as false alerts.
    """
    site_day_report, intervals = monitoring_exposure(monitoring_windows, outage_windows=outage_windows)
    valid_site_days = site_day_report["valid_site_days"]

    # Track unique OPEN transitions per (target_id, incident_id) with chronological ordering.
    seen_event_ids: dict[tuple[str, str, str], tuple[datetime, str]] = {}
    open_alerts: list[dict[str, Any]] = []
    update_count = 0
    recovered_count = 0
    active_by_incident: dict[tuple[str, str], bool] = {}

    parsed_events: list[tuple[int, datetime, dict[str, Any]]] = []
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise ValueError(f"events[{idx}] must be a mapping")
        if ev.get("incident_kind") != incident_kind:
            continue
        ts = _parse_utc(ev.get("timestamp_utc"), f"events[{idx}].timestamp_utc")
        parsed_events.append((idx, ts, ev))

    parsed_events.sort(key=lambda item: (item[1], item[0]))

    for idx, ts, ev in parsed_events:
        action = ev.get("incident_action")
        if action not in ("OPEN", "UPDATE", "RECOVERED"):
            continue
        event_id = str(ev.get("event_id") or "")
        site = str(ev.get("target_id") or ev.get("site_id") or "").strip()
        inc_id = str(ev.get("incident_id") or "").strip()
        if not site or not inc_id or not event_id.strip():
            raise ValueError(f"events[{idx}] lifecycle transition requires site, incident_id and event_id")
        dedup_ev = (site, inc_id, event_id)
        if dedup_ev in seen_event_ids:
            if seen_event_ids[dedup_ev] != (ts, action):
                raise ValueError(f"events[{idx}] conflicting reuse of lifecycle event ID {event_id!r}")
            continue
        seen_event_ids[dedup_ev] = (ts, action)
        if action == "OPEN" and monitoring_windows and not any(
            start <= ts < end for start, end in intervals.get(site, ())
        ):
            raise ValueError(
                f"events[{idx}] OPEN at {ts.isoformat()} outside effective coverage for site {site!r}"
            )

        attributed = ev.get("attributed_incident_id")
        if attributed is None and event_attributions and event_id in event_attributions:
            attributed = event_attributions[event_id]

        key = (site, inc_id)
        if action == "OPEN":
            # Only emit a new OPEN if this incident isn't currently active (supports reopen after RECOVERED).
            if not active_by_incident.get(key, False):
                active_by_incident[key] = True
                open_alerts.append(
                    {
                        "event_index": idx,
                        "site_id": site,
                        "incident_id": inc_id,
                        "event_id": event_id,
                        "opened_at_utc": ts,
                        "attributed_incident_id": str(attributed).strip() if attributed else None,
                    }
                )
        elif action == "UPDATE":
            update_count += 1
        elif action == "RECOVERED":
            recovered_count += 1
            active_by_incident[key] = False

    if ground_truth_incidents is None:
        return {
            "source": "RUNTIME_LIFECYCLE_EVENTS",
            "interval_convention": "monitoring_windows=[start,end);ground_truth=[start,end]",
            "incident_kind": incident_kind,
            "unique_open_alerts": len(open_alerts),
            "update_events": update_count,
            "recovered_events": recovered_count,
            "ground_truth_available": False,
            "ground_truth_confirmed_empty": False,
            "detected_incidents": None,
            "missed_incidents": None,
            "observed_incidents": None,
            "partially_observed_incidents": None,
            "unobserved_incidents": None,
            "missed_observed_incidents": None,
            "false_alert_opens": None,
            "incident_recall": None,
            "time_to_first_open_sec": {"mean_sec": None, "p95_sec": None},
            "valid_site_days": valid_site_days,
            "site_days_report": site_day_report,
            "operational_false_alerts_per_site_day": None,
            "operational_rate_reason": "MISSING_GROUND_TRUTH_INCIDENTS",
        }

    gt_entries: list[dict[str, Any]] = []
    gt_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    seen_truth: set[tuple[str, str]] = set()
    for idx, gt in enumerate(ground_truth_incidents):
        if not isinstance(gt, dict):
            raise ValueError(f"ground_truth_incidents[{idx}] must be a mapping")
        site = str(gt.get("site_id") or "").strip()
        gt_id = str(gt.get("incident_id") or "").strip()
        if not site or not gt_id:
            raise ValueError(f"ground_truth_incidents[{idx}] requires site_id and incident_id")
        if (site, gt_id) in seen_truth:
            raise ValueError(f"ground_truth_incidents[{idx}] duplicate ground truth key ({site!r}, {gt_id!r})")
        seen_truth.add((site, gt_id))
        start_dt = _parse_utc(gt.get("started_at_utc"), f"ground_truth_incidents[{idx}].started_at_utc")
        end_dt = (
            _parse_utc(gt["ended_at_utc"], f"ground_truth_incidents[{idx}].ended_at_utc")
            if gt.get("ended_at_utc") is not None
            else None
        )
        if end_dt is not None and end_dt < start_dt:
            raise ValueError(f"ground_truth_incidents[{idx}] ended_at_utc precedes started_at_utc")
        obs_status = (
            _gt_observability(start_dt, end_dt, intervals.get(site, []))
            if monitoring_windows
            else "unknown"
        )
        entry = {
            "index": idx,
            "site_id": site,
            "incident_id": gt_id,
            "started_at_utc": start_dt,
            "ended_at_utc": end_dt,
            "observability": obs_status,
            "matched_open": None,
        }
        gt_entries.append(entry)
        gt_by_key[(site, gt_id)] = entry

    # Detect overlapping ground-truth incidents on the same site.
    gt_entries.sort(key=lambda g: (g["site_id"], g["started_at_utc"], g["index"]))
    overlapping_keys: set[tuple[str, str]] = set()
    for previous, current in zip(gt_entries, gt_entries[1:]):
        if previous["site_id"] == current["site_id"] and (
            previous["ended_at_utc"] is None or current["started_at_utc"] <= previous["ended_at_utc"]
        ):
            overlapping_keys.add((previous["site_id"], previous["incident_id"]))
            overlapping_keys.add((current["site_id"], current["incident_id"]))

    if overlapping_keys:
        # Allow overlap ONLY if every OPEN matching an overlapping interval carries explicit attribution.
        for alert in open_alerts:
            matching_overlap = [
                gt
                for gt in gt_entries
                if gt["site_id"] == alert["site_id"]
                and (gt["site_id"], gt["incident_id"]) in overlapping_keys
                and alert["opened_at_utc"] >= gt["started_at_utc"]
                and (gt["ended_at_utc"] is None or alert["opened_at_utc"] <= gt["ended_at_utc"])
            ]
            if matching_overlap and not alert.get("attributed_incident_id"):
                raise ValueError(
                    f"events[{alert['event_index']}] overlaps multiple ground truth incidents on site "
                    f"{alert['site_id']!r} and requires explicit event attribution"
                )

    false_alert_opens = 0
    matched_gt_ids: set[tuple[str, str]] = set()
    ttfo_secs: list[float] = []

    for alert in open_alerts:
        matched_gt = None
        if alert.get("attributed_incident_id"):
            cand = gt_by_key.get((alert["site_id"], alert["attributed_incident_id"]))
            if cand is None:
                raise ValueError(
                    f"events[{alert['event_index']}] attributed_incident_id "
                    f"{alert['attributed_incident_id']!r} not found in ground truth for site {alert['site_id']!r}"
                )
            if alert["opened_at_utc"] < cand["started_at_utc"]:
                matched_gt = None
            elif cand["ended_at_utc"] is not None and alert["opened_at_utc"] > cand["ended_at_utc"]:
                matched_gt = None
            else:
                matched_gt = cand
        else:
            for gt in gt_entries:
                if gt["site_id"] != alert["site_id"]:
                    continue
                if alert["opened_at_utc"] < gt["started_at_utc"]:
                    continue
                if gt["ended_at_utc"] is not None and alert["opened_at_utc"] > gt["ended_at_utc"]:
                    continue
                matched_gt = gt
                break
        if matched_gt is None:
            false_alert_opens += 1
        else:
            gt_key = (matched_gt["site_id"], matched_gt["incident_id"])
            if gt_key not in matched_gt_ids:
                matched_gt_ids.add(gt_key)
                matched_gt["matched_open"] = alert["opened_at_utc"].isoformat()
                ttfo_secs.append((alert["opened_at_utc"] - matched_gt["started_at_utc"]).total_seconds())

    total_gt = len(gt_entries)
    detected_count = len(matched_gt_ids)
    missed_count = total_gt - detected_count
    observed_count = sum(1 for g in gt_entries if g["observability"] == "observed") if monitoring_windows else None
    partial_count = sum(1 for g in gt_entries if g["observability"] == "partial") if monitoring_windows else None
    unobserved_count = sum(1 for g in gt_entries if g["observability"] == "unobserved") if monitoring_windows else None
    missed_observed = (
        sum(
            1
            for g in gt_entries
            if g["observability"] in {"observed", "partial"}
            and (g["site_id"], g["incident_id"]) not in matched_gt_ids
        )
        if monitoring_windows
        else None
    )

    ttfo_stats: dict[str, float | None] = {"mean_sec": None, "p95_sec": None}
    if ttfo_secs:
        arr = np.asarray(ttfo_secs, dtype=np.float64)
        ttfo_stats = {
            "mean_sec": round(float(np.mean(arr)), 3),
            "p95_sec": round(float(np.percentile(arr, 95)), 3),
        }

    op_rate: float | None = None
    op_reason: str | None = None
    if valid_site_days is not None and valid_site_days > 0.0:
        op_rate = round(false_alert_opens / valid_site_days, 6)
    else:
        op_reason = site_day_report["reason"]

    return {
        "source": "RUNTIME_LIFECYCLE_EVENTS",
        "interval_convention": "monitoring_windows=[start,end);ground_truth=[start,end]",
        "incident_kind": incident_kind,
        "unique_open_alerts": len(open_alerts),
        "update_events": update_count,
        "recovered_events": recovered_count,
        "ground_truth_available": True,
        "ground_truth_confirmed_empty": total_gt == 0,
        "true_incidents": total_gt,
        "detected_incidents": detected_count,
        "missed_incidents": missed_count,
        "observed_incidents": observed_count,
        "partially_observed_incidents": partial_count,
        "unobserved_incidents": unobserved_count,
        "missed_observed_incidents": missed_observed,
        "false_alert_opens": false_alert_opens,
        "incident_recall": round(detected_count / total_gt, 6) if total_gt > 0 else None,
        "time_to_first_open_sec": ttfo_stats,
        "valid_site_days": valid_site_days,
        "site_days_report": site_day_report,
        "operational_false_alerts_per_site_day": op_rate,
        "operational_rate_reason": op_reason,
    }
