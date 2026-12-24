"""Unit tests for visual/text/DOM comparison and the P2 decision table."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from web_deface_detect.compare import DiffMetrics, PageSnapshot, Rect, compare_snapshots
from web_deface_detect.config import ThresholdsConfig
from web_deface_detect.decision import (
    decide_needs_baseline,
    decide_non_ok_capture,
    evaluate_diff,
)


def _save_img(path: Path, color: tuple[int, int, int], box: tuple[int, int, int, int] | None = None, box_color=(255, 0, 0)) -> Path:
    img = Image.new("RGB", (320, 240), color)
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=box_color)
    img.save(path, format="PNG")
    return path


def _snap(**overrides) -> PageSnapshot:
    base = dict(
        title="Portal Alpha",
        visible_text="Welcome to Portal Alpha citizen services directory and notices",
        main_text="Welcome to Portal Alpha citizen services directory and notices",
        dom_signature="html body header main h1 p footer",
        links=("http://portal.local/services",),
        external_links=(),
        script_srcs=(),
        iframe_srcs=(),
        viewport_height=240,
        full_page_height=240,
    )
    base.update(overrides)
    return PageSnapshot(**base)


def test_p2_row1_needs_baseline():
    th = ThresholdsConfig()
    r1 = decide_needs_baseline(capture_status="OK", ml_status="DISABLED", thresholds=th)
    assert r1.content_verdict == "NEEDS_BASELINE"
    assert "NO_APPROVED_BASELINE" in r1.reason_codes

    r2 = decide_needs_baseline(
        capture_status="OK", ml_status="DISABLED", thresholds=th, incompatible_profile=True
    )
    assert r2.content_verdict == "NEEDS_BASELINE"
    assert "BASELINE_RENDER_PROFILE_MISMATCH" in r2.reason_codes


def test_p2_row2_unchanged_with_ignored_clock_region(tmp_path: Path):
    base_img = _save_img(tmp_path / "b.png", (240, 240, 240), box=(10, 10, 70, 30), box_color=(10, 10, 10))
    curr_img = _save_img(tmp_path / "c.png", (240, 240, 240), box=(10, 10, 70, 30), box_color=(200, 50, 50))
    rect = Rect(x=8, y=8, width=64, height=24)

    metrics = compare_snapshots(
        baseline_viewport_path=base_img,
        current_viewport_path=curr_img,
        baseline_full_path=None,
        current_full_path=None,
        baseline_snapshot=_snap(ignored_rects_viewport=(rect,)),
        current_snapshot=_snap(ignored_rects_viewport=(rect,)),
    )
    assert not metrics.mask_cap_exceeded
    dec = evaluate_diff(
        metrics=metrics, thresholds=ThresholdsConfig(), baseline_id="bl_1", ml_status="DISABLED"
    )
    assert dec.content_verdict == "UNCHANGED"


def test_mask_area_cap_exceeded_is_rejected(tmp_path: Path):
    base_img = _save_img(tmp_path / "b.png", (240, 240, 240))
    curr_img = _save_img(tmp_path / "c.png", (10, 10, 10))
    huge_rect = Rect(x=0, y=0, width=320, height=200)  # > 80% masked

    metrics = compare_snapshots(
        baseline_viewport_path=base_img,
        current_viewport_path=curr_img,
        baseline_full_path=None,
        current_full_path=None,
        baseline_snapshot=_snap(ignored_rects_viewport=(huge_rect,)),
        current_snapshot=_snap(ignored_rects_viewport=(huge_rect,)),
        max_mask_area_ratio=0.25,
    )
    assert metrics.mask_cap_exceeded is True
    dec = evaluate_diff(
        metrics=metrics, thresholds=ThresholdsConfig(), baseline_id="bl_1", ml_status="DISABLED"
    )
    assert dec.content_verdict == "REVIEW"
    assert "MASK_AREA_CAP_EXCEEDED" in dec.reason_codes


def test_p2_row3_single_signal_banner_not_defacement():
    metrics = DiffMetrics(
        viewport_ssim=0.80,
        below_fold_ssim=None,
        phash_distance=8,
        changed_pixel_ratio=0.12,
        below_fold_changed_pixel_ratio=None,
        masked_area_ratio=0.0,
        mask_cap_exceeded=False,
        title_changed=False,
        text_similarity=0.90,
        main_text_similarity=0.98,
        dom_similarity=0.96,
    )
    dec = evaluate_diff(
        metrics=metrics, thresholds=ThresholdsConfig(), baseline_id="bl_1", ml_status="DISABLED"
    )
    assert dec.content_verdict in {"CHANGED", "REVIEW"}
    assert dec.content_verdict != "SUSPECTED_DEFACEMENT"


def test_p2_row4_multi_signal_requires_recapture_then_confirms():
    metrics = DiffMetrics(
        viewport_ssim=0.15,
        below_fold_ssim=None,
        phash_distance=30,
        changed_pixel_ratio=0.88,
        below_fold_changed_pixel_ratio=None,
        masked_area_ratio=0.0,
        mask_cap_exceeded=False,
        title_changed=True,
        text_similarity=0.10,
        main_text_similarity=0.08,
        dom_similarity=0.25,
        defacement_keyword_hits_added=("hacked by",),
    )
    d1 = evaluate_diff(
        metrics=metrics,
        thresholds=ThresholdsConfig(recapture_confirm=True),
        baseline_id="bl_1",
        ml_status="DISABLED",
        is_recapture_confirmation=False,
    )
    assert d1.needs_recapture is True
    assert d1.content_verdict == "REVIEW"

    d2 = evaluate_diff(
        metrics=metrics,
        thresholds=ThresholdsConfig(recapture_confirm=True),
        baseline_id="bl_1",
        ml_status="DISABLED",
        is_recapture_confirmation=True,
    )
    assert d2.content_verdict == "SUSPECTED_DEFACEMENT"
    assert d2.stable_change_signature == d1.stable_change_signature


def test_p2_row5_identical_visual_with_footer_iframe_triggers_review():
    metrics = DiffMetrics(
        viewport_ssim=0.999,
        below_fold_ssim=0.91,
        phash_distance=0,
        changed_pixel_ratio=0.001,
        below_fold_changed_pixel_ratio=0.08,
        masked_area_ratio=0.0,
        mask_cap_exceeded=False,
        title_changed=False,
        text_similarity=0.99,
        main_text_similarity=0.99,
        dom_similarity=0.96,
        added_external_links=("http://suspicious.invalid/casino",),
        added_iframes=("http://untrusted.invalid/frame",),
        below_fold_change_detected=True,
        has_below_fold=True,
    )
    dec = evaluate_diff(
        metrics=metrics, thresholds=ThresholdsConfig(), baseline_id="bl_1", ml_status="DISABLED"
    )
    assert dec.content_verdict == "REVIEW"
    assert "SUSPICIOUS_IFRAME_ADDED" in dec.reason_codes
    assert "SUSPICIOUS_LINK_ADDED" in dec.reason_codes
    assert "BELOW_FOLD_CHANGE" in dec.reason_codes


def test_p2_row6_and_row7_non_ok_and_policy_blocked():
    th = ThresholdsConfig()
    d503 = decide_non_ok_capture(
        capture_status="HTTP_5XX",
        capture_reason_codes=["HTTP_STATUS_503"],
        ml_status="DISABLED",
        thresholds=th,
        baseline_id="bl_1",
    )
    assert d503.content_verdict == "INCONCLUSIVE"
    assert d503.capture_status == "HTTP_5XX"

    dpol = decide_non_ok_capture(
        capture_status="POLICY_BLOCKED",
        capture_reason_codes=["OUT_OF_SCOPE_REDIRECT"],
        ml_status="DISABLED",
        thresholds=th,
        baseline_id="bl_1",
    )
    assert dpol.content_verdict == "INCONCLUSIVE"
    assert dpol.capture_status == "POLICY_BLOCKED"
    assert "OUT_OF_SCOPE_REDIRECT" in dpol.reason_codes


def test_ml_never_overrides_content_verdict():
    """Observation-only ML cannot turn UNCHANGED into SUSPECTED_DEFACEMENT or vice versa."""
    metrics = DiffMetrics(
        viewport_ssim=1.0,
        below_fold_ssim=None,
        phash_distance=0,
        changed_pixel_ratio=0.0,
        below_fold_changed_pixel_ratio=None,
        masked_area_ratio=0.0,
        mask_cap_exceeded=False,
        title_changed=False,
        text_similarity=1.0,
        main_text_similarity=1.0,
        dom_similarity=1.0,
    )
    dec = evaluate_diff(
        metrics=metrics,
        thresholds=ThresholdsConfig(),
        baseline_id="bl_1",
        ml_status="OBSERVED",
        ml_reason_codes=["ML_OBSERVATION_ONLY_UNVERIFIED_LABELS"],
    )
    assert dec.content_verdict == "UNCHANGED"
    assert dec.ml_status == "OBSERVED"
