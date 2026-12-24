"""Single-target scan orchestration connecting capture, compare, decision, ML, storage, incidents, and alerts.

Transactional guarantees:
- Incident transitions, scan row, scan_events rows (stable event_ids), and webhook outbox
  entries are committed inside ONE atomic SQLite transaction.
- Failures BEFORE commit roll back completely (zero lost OPEN/UPDATE/RECOVERED transitions).
- ALL external I/O (HTML report rendering, JSONL append, console output, webhook dispatch)
  occurs ONLY AFTER commit. Pending JSONL/webhook items remain replayable across restarts.
"""

from __future__ import annotations

import dataclasses
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from . import EVENT_SCHEMA_VERSION
from .alerts import build_idempotency_key, emit_event
from .capture import CaptureResult, capture_target
from .compare import PageSnapshot, Rect, compare_snapshots
from .config import AppConfig, TargetConfig
from .decision import (
    DecisionResult,
    decide_needs_baseline,
    decide_non_ok_capture,
    evaluate_diff,
)
from .detectors.base import DetectorRegistry
from .evidence import atomic_write_json, random_evidence_path
from .incidents import process_incident_state
from .ml import MLAdapter
from .network_policy import TestNetworkAllowance, redact_url
from .report import render_html_report
from .storage import MonitorStore, utc_now_iso


def snapshot_to_dict(snap: PageSnapshot) -> dict[str, Any]:
    return {
        "title": snap.title,
        "visible_text": snap.visible_text,
        "main_text": snap.main_text,
        "dom_signature": snap.dom_signature,
        "links": list(snap.links),
        "external_links": list(snap.external_links),
        "script_srcs": list(snap.script_srcs),
        "iframe_srcs": list(snap.iframe_srcs),
        "ignored_rects_viewport": [dataclasses.asdict(r) for r in snap.ignored_rects_viewport],
        "ignored_rects_full": [dataclasses.asdict(r) for r in snap.ignored_rects_full],
        "full_page_truncated": snap.full_page_truncated,
        "full_page_height": snap.full_page_height,
        "viewport_height": snap.viewport_height,
        "dom_pqgrams": list(snap.dom_pqgrams),
        "inline_script_hashes": list(snap.inline_script_hashes),
        "form_actions": list(snap.form_actions),
        "script_sri": [list(pair) for pair in snap.script_sri],
        "security_headers": [list(pair) for pair in snap.security_headers],
    }


def snapshot_from_dict(d: dict[str, Any]) -> PageSnapshot:
    return PageSnapshot(
        title=str(d.get("title", "")),
        visible_text=str(d.get("visible_text", "")),
        main_text=str(d.get("main_text", "")),
        dom_signature=str(d.get("dom_signature", "")),
        links=tuple(str(u) for u in (d.get("links") or ())),
        external_links=tuple(str(u) for u in (d.get("external_links") or ())),
        script_srcs=tuple(str(u) for u in (d.get("script_srcs") or ())),
        iframe_srcs=tuple(str(u) for u in (d.get("iframe_srcs") or ())),
        ignored_rects_viewport=tuple(
            Rect(**r) for r in (d.get("ignored_rects_viewport") or ())
        ),
        ignored_rects_full=tuple(
            Rect(**r) for r in (d.get("ignored_rects_full") or ())
        ),
        full_page_truncated=bool(d.get("full_page_truncated", False)),
        full_page_height=int(d.get("full_page_height", 0)),
        viewport_height=int(d.get("viewport_height", 0)),
        dom_pqgrams=tuple(str(g) for g in (d.get("dom_pqgrams") or ())),
        inline_script_hashes=tuple(str(h) for h in (d.get("inline_script_hashes") or ())),
        form_actions=tuple(str(a) for a in (d.get("form_actions") or ())),
        script_sri=tuple(
            (str(pair[0]), str(pair[1]))
            for pair in (d.get("script_sri") or ())
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ),
        security_headers=tuple(
            (str(pair[0]), str(pair[1]))
            for pair in (d.get("security_headers") or ())
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ),
    )


class MonitorEngine:
    """High-level monitor engine with lazy ML loading (loaded once per instance)."""

    def __init__(
        self,
        config: AppConfig,
        store: MonitorStore,
        *,
        ml_adapter: MLAdapter | None = None,
        test_allowance: TestNetworkAllowance | None = None,
        detector_registry: DetectorRegistry | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.ml_adapter = ml_adapter or MLAdapter(config.ml)
        self.test_allowance = test_allowance
        self.detector_registry = detector_registry

    def capture_baseline_draft(self, target: TargetConfig) -> dict[str, Any]:
        cap = capture_target(
            target=target,
            render=self.config.render,
            policy=self.config.policy,
            evidence_dir=self.config.storage.evidence_dir,
            test_allowance=self.test_allowance,
        )
        snap_dict = snapshot_to_dict(cap.snapshot) if cap.snapshot else {}
        return self.store.create_baseline_draft(
            target_id=target.id,
            render_profile_hash=self.config.render.profile_hash(),
            render_profile_dict=self.config.render.profile_dict(),
            capture_status=cap.capture_status,
            viewport_path=cap.viewport_path,
            full_page_path=cap.full_page_path,
            snapshot_dict=snap_dict,
            content_sha256=cap.content_sha256,
        )

    def _run_ml_if_available(self, image_path: str | None) -> tuple[str, list[str], dict[str, Any]]:
        if not self.config.ml.enabled:
            res = self.ml_adapter.predict_image(image_path) if image_path else self.ml_adapter.check_availability()
            return res.ml_status, res.reason_codes, res.to_dict()
        if not image_path:
            res = self.ml_adapter.check_availability()
            return res.ml_status, res.reason_codes, res.to_dict()
        res = self.ml_adapter.predict_image(image_path)
        return res.ml_status, res.reason_codes, res.to_dict()

    def scan_target(
        self,
        target: TargetConfig,
        *,
        console_stream: Any = None,
        allow_http_webhook_for_test: bool = False,
        webhook_ssl_context: Any = None,
        generate_report_for_actionable: bool = True,
    ) -> dict[str, Any]:
        start_total = time.monotonic()
        scan_id = f"scn_{uuid.uuid4().hex[:12]}"
        ts_utc = utc_now_iso()
        evidence_dir = Path(self.config.storage.evidence_dir)

        baseline = self.store.get_approved_baseline(target.id)
        baseline_id = baseline["baseline_id"] if baseline else None

        cap: CaptureResult = capture_target(
            target=target,
            render=self.config.render,
            policy=self.config.policy,
            evidence_dir=evidence_dir,
            test_allowance=self.test_allowance,
        )

        ml_status, ml_reasons, ml_detail = self._run_ml_if_available(cap.viewport_path)

        diff_summary: dict[str, Any] | None = None
        diff_image_path: str | None = None
        diff_summary_path: str | None = None
        initial_diff_path: str | None = None
        observations: list[dict[str, Any]] = []
        recapture_used = False
        decision: DecisionResult

        if cap.capture_status != "OK" or cap.snapshot is None or not cap.viewport_path:
            decision = decide_non_ok_capture(
                capture_status=cap.capture_status,
                capture_reason_codes=cap.reason_codes,
                ml_status=ml_status,
                thresholds=self.config.thresholds,
                baseline_id=baseline_id,
            )
        elif baseline is None:
            decision = decide_needs_baseline(
                capture_status=cap.capture_status,
                ml_status=ml_status,
                thresholds=self.config.thresholds,
                incompatible_profile=False,
            )
        elif baseline["render_profile_hash"] != self.config.render.profile_hash():
            decision = decide_needs_baseline(
                capture_status=cap.capture_status,
                ml_status=ml_status,
                thresholds=self.config.thresholds,
                incompatible_profile=True,
            )
        else:
            base_snap = snapshot_from_dict(baseline["snapshot"])
            diff_img_candidate = random_evidence_path(evidence_dir, ".png")
            metrics = compare_snapshots(
                baseline_viewport_path=baseline["viewport_path"],
                current_viewport_path=cap.viewport_path,
                baseline_full_path=baseline.get("full_page_path"),
                current_full_path=cap.full_page_path,
                baseline_snapshot=base_snap,
                current_snapshot=cap.snapshot,
                max_mask_area_ratio=target.max_mask_area_ratio,
                ssim_below_fold_review_max=self.config.thresholds.ssim_below_fold_review_max,
                important_link_patterns=target.important_link_patterns,
                current_capture_reason_codes=tuple(cap.reason_codes),
                diff_output_path=diff_img_candidate,
                detector_registry=self.detector_registry,
            )
            diff_summary = metrics.diff_summary
            initial_decision = evaluate_diff(
                metrics=metrics,
                thresholds=self.config.thresholds,
                baseline_id=baseline["baseline_id"],
                ml_status=ml_status,
                ml_reason_codes=ml_reasons if self.config.ml.enabled else None,
                capture_status=cap.capture_status,
                is_recapture_confirmation=False,
            )
            decision = initial_decision

            if initial_decision.needs_recapture:
                recapture_used = True
                initial_obs = {
                    "observation_id": f"obs_{uuid.uuid4().hex[:10]}",
                    "role": "initial",
                    "timestamp_utc": ts_utc,
                    "capture_status": cap.capture_status,
                    "http_status": cap.http_status,
                    "viewport_path": cap.viewport_path,
                    "diff_image_path": str(diff_img_candidate),
                    "reason_codes": list(initial_decision.reason_codes),
                    "scores": dict(initial_decision.scores),
                }
                observations.append(initial_obs)
                initial_diff_path = str(diff_img_candidate)

                recap_ts = utc_now_iso()
                recap = capture_target(
                    target=target,
                    render=self.config.render,
                    policy=self.config.policy,
                    evidence_dir=evidence_dir,
                    test_allowance=self.test_allowance,
                )
                if recap.capture_status != "OK" or recap.snapshot is None or not recap.viewport_path:
                    recap_obs = {
                        "observation_id": f"obs_{uuid.uuid4().hex[:10]}",
                        "role": "recapture",
                        "timestamp_utc": recap_ts,
                        "capture_status": recap.capture_status,
                        "http_status": recap.http_status,
                        "viewport_path": recap.viewport_path,
                        "diff_image_path": None,
                        "reason_codes": list(recap.reason_codes),
                        "scores": {},
                    }
                    observations.append(recap_obs)
                    preserved_reasons = list(
                        dict.fromkeys([*initial_decision.reason_codes, "RECAPTURE_FAILED", *recap.reason_codes])
                    )
                    decision = DecisionResult(
                        capture_status=recap.capture_status,
                        content_verdict="INCONCLUSIVE",
                        ml_status=ml_status,
                        reason_codes=preserved_reasons,
                        scores=initial_decision.scores,
                        thresholds=initial_decision.thresholds,
                        rules_version=initial_decision.rules_version,
                        baseline_id=baseline["baseline_id"],
                        severity="HIGH",
                        stable_change_signature=initial_decision.stable_change_signature,
                        metadata={
                            "initial_suspicion_preserved": True,
                            "initial_http_status": cap.http_status,
                            "recapture_http_status": recap.http_status,
                            "initial_timestamp_utc": ts_utc,
                            "recapture_timestamp_utc": recap_ts,
                        },
                    )
                    diff_image_path = str(diff_img_candidate)
                else:
                    diff_img_confirm = random_evidence_path(evidence_dir, ".png")
                    metrics2 = compare_snapshots(
                        baseline_viewport_path=baseline["viewport_path"],
                        current_viewport_path=recap.viewport_path,
                        baseline_full_path=baseline.get("full_page_path"),
                        current_full_path=recap.full_page_path,
                        baseline_snapshot=base_snap,
                        current_snapshot=recap.snapshot,
                        max_mask_area_ratio=target.max_mask_area_ratio,
                        ssim_below_fold_review_max=self.config.thresholds.ssim_below_fold_review_max,
                        important_link_patterns=target.important_link_patterns,
                        current_capture_reason_codes=tuple(recap.reason_codes),
                        diff_output_path=diff_img_confirm,
                        detector_registry=self.detector_registry,
                    )
                    recap_ml_status, recap_ml_reasons, recap_ml_detail = self._run_ml_if_available(
                        recap.viewport_path
                    )
                    recap_decision = evaluate_diff(
                        metrics=metrics2,
                        thresholds=self.config.thresholds,
                        baseline_id=baseline["baseline_id"],
                        ml_status=recap_ml_status,
                        ml_reason_codes=recap_ml_reasons if self.config.ml.enabled else None,
                        capture_status=recap.capture_status,
                        is_recapture_confirmation=True,
                    )
                    recap_obs = {
                        "observation_id": f"obs_{uuid.uuid4().hex[:10]}",
                        "role": "recapture",
                        "timestamp_utc": recap_ts,
                        "capture_status": recap.capture_status,
                        "http_status": recap.http_status,
                        "viewport_path": recap.viewport_path,
                        "diff_image_path": str(diff_img_confirm),
                        "reason_codes": list(recap_decision.reason_codes),
                        "scores": dict(recap_decision.scores),
                    }
                    observations.append(recap_obs)

                    if recap_decision.content_verdict == "SUSPECTED_DEFACEMENT":
                        diff_img_candidate.unlink(missing_ok=True)
                        initial_diff_path = None
                        diff_image_path = str(diff_img_confirm)
                        diff_summary = metrics2.diff_summary
                        cap = recap
                        ml_status, ml_reasons, ml_detail = (
                            recap_ml_status,
                            recap_ml_reasons,
                            recap_ml_detail,
                        )
                        decision = recap_decision
                    else:
                        # Recapture disagrees with initial takeover suspicion:
                        # Preserve BOTH observations & initial diff, NEVER report UNCHANGED.
                        diff_image_path = str(diff_img_candidate)
                        disagree_reasons = list(
                            dict.fromkeys(
                                [
                                    *initial_decision.reason_codes,
                                    "RECAPTURE_DISAGREEMENT",
                                    *recap_decision.reason_codes,
                                ]
                            )
                        )
                        decision = DecisionResult(
                            capture_status=recap.capture_status,
                            content_verdict="REVIEW",
                            ml_status=recap_ml_status,
                            reason_codes=disagree_reasons,
                            scores=initial_decision.scores,
                            thresholds=initial_decision.thresholds,
                            rules_version=initial_decision.rules_version,
                            baseline_id=baseline["baseline_id"],
                            severity="MEDIUM",
                            stable_change_signature=initial_decision.stable_change_signature,
                            metadata={
                                "initial_suspicion_preserved": True,
                                "recapture_verdict": recap_decision.content_verdict,
                            },
                        )
            else:
                if decision.content_verdict == "UNCHANGED":
                    diff_img_candidate.unlink(missing_ok=True)
                    diff_image_path = None
                else:
                    diff_image_path = str(diff_img_candidate)

            if diff_summary is not None and diff_image_path is not None:
                diff_json_path = random_evidence_path(evidence_dir, ".json")
                atomic_write_json(diff_json_path, diff_summary)
                diff_summary_path = str(diff_json_path)

        evidence_paths: dict[str, Any] = {
            "baseline_viewport": baseline["viewport_path"] if baseline else None,
            "current_viewport": cap.viewport_path,
            "current_full_page": cap.full_page_path,
            "diff_image": diff_image_path,
            "diff_summary": diff_summary_path,
        }
        if initial_diff_path and initial_diff_path != diff_image_path:
            evidence_paths["initial_diff_image"] = initial_diff_path

        duration_ms = int((time.monotonic() - start_total) * 1000)

        # ---- ONE atomic SQLite transaction: incidents + scan + scan_events + outbox ----
        events_to_emit: list[dict[str, Any]] = []
        with self.store.transaction():
            flat_ev = {k: v for k, v in evidence_paths.items() if isinstance(v, str)}
            for obs in observations:
                if obs.get("viewport_path"):
                    flat_ev[f"{obs['role']}_viewport"] = obs["viewport_path"]
                if obs.get("diff_image_path"):
                    flat_ev[f"{obs['role']}_diff_image"] = obs["diff_image_path"]

            incident_id, transitions = process_incident_state(
                store=self.store,
                target_id=target.id,
                scan_id=scan_id,
                decision=decision,
                evidence_paths=flat_ev,
                recovery_consecutive_clean=self.config.thresholds.recovery_consecutive_clean,
            )

            primary_action = transitions[0].action if transitions else None
            primary_incident_id = (
                transitions[0].incident["incident_id"] if transitions else incident_id
            )
            primary_kind = transitions[0].incident["incident_kind"] if transitions else None

            event: dict[str, Any] = {
                "event_schema_version": EVENT_SCHEMA_VERSION,
                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                "scan_id": scan_id,
                "target_id": target.id,
                "url": redact_url(target.url),
                "final_url": cap.final_url_redacted,
                "http_status": cap.http_status,
                "redirect_chain": cap.redirect_chain_redacted,
                "blocked_requests": cap.blocked_requests,
                "timestamp_utc": ts_utc,
                "capture_status": decision.capture_status,
                "content_verdict": decision.content_verdict,
                "ml_status": decision.ml_status,
                "ml_detail": ml_detail,
                "reason_codes": list(decision.reason_codes),
                "scores": decision.scores,
                "thresholds": decision.thresholds,
                "rules_version": decision.rules_version,
                "baseline_id": decision.baseline_id,
                "incident_id": primary_incident_id,
                "incident_kind": primary_kind,
                "incident_action": primary_action,
                "recapture_used": recapture_used,
                "duration_ms": duration_ms,
                "evidence": dict(evidence_paths),
            }
            if observations:
                event["observations"] = observations

            if not transitions:
                events_to_emit.append(event)
            else:
                for idx, tr in enumerate(transitions):
                    tr_event = dict(event)
                    if idx > 0:
                        tr_event["event_id"] = f"evt_{uuid.uuid4().hex[:12]}"
                    tr_event["incident_id"] = tr.incident["incident_id"]
                    tr_event["incident_kind"] = tr.incident["incident_kind"]
                    tr_event["incident_action"] = tr.action
                    tr_event["incident_status"] = tr.incident["status"]
                    events_to_emit.append(tr_event)

            event["transitions"] = [
                {
                    "action": tr.action,
                    "incident_id": tr.incident["incident_id"],
                    "kind": tr.incident["incident_kind"],
                }
                for tr in transitions
            ]

            # Record scan inside the SAME transaction so any DB write failure rolls back
            # incident state + scan_events + outbox atomically.
            self.store.record_scan(event)

            for ev_item in events_to_emit:
                self.store.insert_scan_event(ev_item, jsonl_emitted=False)
                if self.config.alerts.webhook.enabled and ev_item.get("incident_action") in {
                    "OPEN",
                    "UPDATE",
                    "RECOVERED",
                }:
                    self.store.enqueue_outbox(
                        event_id=ev_item["event_id"],
                        idempotency_key=build_idempotency_key(ev_item),
                        channel="webhook",
                        payload=ev_item,
                    )

        # ---- POST-COMMIT external I/O (HTML report, JSONL, console, webhook) ----
        if generate_report_for_actionable and (
            decision.content_verdict in {"SUSPECTED_DEFACEMENT", "REVIEW"}
            or primary_action in {"OPEN", "UPDATE"}
        ):
            try:
                rp = random_evidence_path(evidence_dir, ".html")
                baseline_meta = (
                    {
                        "baseline_id": baseline["baseline_id"],
                        "version": baseline["version"],
                        "approved_by": baseline["approved_by"],
                        "approved_at_utc": baseline["approved_at_utc"],
                        "approval_reason": baseline["approval_reason"],
                        "render_profile_hash": baseline["render_profile_hash"],
                        "content_sha256": baseline["content_sha256"],
                    }
                    if baseline
                    else None
                )
                render_html_report(
                    event=event,
                    baseline_meta=baseline_meta,
                    diff_summary=diff_summary,
                    baseline_image_path=baseline["viewport_path"] if baseline else None,
                    current_image_path=cap.viewport_path,
                    diff_image_path=diff_image_path,
                    output_path=rp,
                    embed_images=True,
                )
                report_path = str(rp)
                event["evidence"]["html_report"] = report_path
                for ev_item in events_to_emit:
                    ev_item["evidence"]["html_report"] = report_path
                    self.store.update_scan_event_payload(ev_item["event_id"], ev_item)
                self.store.update_scan_evidence(scan_id, event["evidence"])
                for tr in transitions:
                    if tr.incident["status"] == "OPEN":
                        self.store.attach_incident_evidence(tr.incident["incident_id"], [report_path])
                if primary_incident_id:
                    self.store.attach_incident_evidence(primary_incident_id, [report_path])
            except Exception as exc:
                print(
                    f"[WARN] HTML report render failed post-commit for scan={scan_id}: {exc}",
                    file=sys.stderr,
                )

        # Replay any older committed pending JSONL events first (without duplicating current events).
        current_ids = {x["event_id"] for x in events_to_emit}
        if self.config.alerts.jsonl_enabled:
            from .alerts import rotate_jsonl_if_needed
            from .evidence import append_jsonl_line

            for old_ev in self.store.get_pending_jsonl_events():
                if old_ev["event_id"] in current_ids:
                    continue
                try:
                    if self.config.storage.max_jsonl_bytes > 0:
                        rotate_jsonl_if_needed(
                            self.config.storage.events_jsonl_path,
                            self.config.storage.max_jsonl_bytes,
                        )
                    append_jsonl_line(self.config.storage.events_jsonl_path, old_ev)
                    self.store.mark_scan_event_jsonl_emitted(old_ev["event_id"])
                except Exception as exc:
                    print(
                        f"[WARN] Pending JSONL replay deferred for event={old_ev['event_id']}: {exc}",
                        file=sys.stderr,
                    )
                    break

        for ev_item in events_to_emit:
            emit_event(
                event=ev_item,
                alerts_config=self.config.alerts,
                events_jsonl_path=self.config.storage.events_jsonl_path,
                store=self.store,
                console_stream=console_stream,
                webhook_ssl_context=webhook_ssl_context,
                allow_http_webhook_for_test=allow_http_webhook_for_test,
                max_jsonl_bytes=self.config.storage.max_jsonl_bytes,
            )

        return event
