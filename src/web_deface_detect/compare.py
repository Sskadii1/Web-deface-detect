"""Visual, textual, DOM, link, script, and iframe comparison engine."""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw

from .detectors.base import DetectorContext, DetectorRegistry, SignalFinding
from .detectors.dom_pqgram import compute_pqgram_similarity
from .detectors.supply_chain import compare_supply_chain
from .detectors.text_simhash import (
    compute_shingle_jaccard,
    compute_simhash,
    simhash_similarity,
)
from .detectors.visual_msssim import compute_color_histogram_jsd, compute_msssim
from .network_policy import host_matches_allowlist, redact_url

SUSPICIOUS_DEFACE_KEYWORDS = re.compile(
    r"\b(hacked\s+by|defaced\s+by|pwned\s+by|owned\s+by|greetz\s+to|cyber\s+army|we\s+are\s+legion)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class PageSnapshot:
    title: str
    visible_text: str
    dom_signature: str
    links: tuple[str, ...]
    external_links: tuple[str, ...]
    script_srcs: tuple[str, ...]
    iframe_srcs: tuple[str, ...]
    ignored_rects_viewport: tuple[Rect, ...] = ()
    ignored_rects_full: tuple[Rect, ...] = ()
    main_text: str = ""
    full_page_truncated: bool = False
    full_page_height: int = 0
    viewport_height: int = 0
    dom_pqgrams: tuple[str, ...] = ()
    inline_script_hashes: tuple[str, ...] = ()
    form_actions: tuple[str, ...] = ()
    script_sri: tuple[tuple[str, str], ...] = ()
    security_headers: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class DiffMetrics:
    viewport_ssim: float
    below_fold_ssim: float | None
    phash_distance: int
    changed_pixel_ratio: float
    below_fold_changed_pixel_ratio: float | None
    masked_area_ratio: float
    mask_cap_exceeded: bool
    title_changed: bool
    text_similarity: float
    main_text_similarity: float
    dom_similarity: float
    added_links: tuple[str, ...] = ()
    removed_links: tuple[str, ...] = ()
    added_external_links: tuple[str, ...] = ()
    added_scripts: tuple[str, ...] = ()
    added_iframes: tuple[str, ...] = ()
    changed_regions: list[dict[str, int]] = field(default_factory=list)
    defacement_keyword_hits_added: tuple[str, ...] = ()
    below_fold_change_detected: bool = False
    has_below_fold: bool = False
    important_links_changed: tuple[str, ...] = ()
    compared_scope: str = "FULL_PAGE"  # FULL_PAGE | VIEWPORT_ONLY
    missing_coverage_reasons: tuple[str, ...] = ()
    ms_ssim: float | None = None
    color_jsd: float | None = None
    dom_pqgram_similarity: float | None = None
    text_simhash_similarity: float | None = None
    text_shingle_jaccard: float | None = None
    added_inline_script_hashes: tuple[str, ...] = ()
    added_form_actions: tuple[str, ...] = ()
    sri_removed_scripts: tuple[str, ...] = ()
    degraded_security_headers: tuple[str, ...] = ()
    plugin_findings: tuple[SignalFinding, ...] = ()
    diff_summary: dict[str, Any] = field(default_factory=dict)

    def to_scores_dict(self) -> dict[str, Any]:
        return {
            "viewport_ssim": round(self.viewport_ssim, 6),
            "ms_ssim": round(self.ms_ssim, 6) if self.ms_ssim is not None else None,
            "color_jsd": round(self.color_jsd, 6) if self.color_jsd is not None else None,
            "below_fold_ssim": (
                round(self.below_fold_ssim, 6)
                if self.below_fold_ssim is not None
                else None
            ),
            "phash_distance": self.phash_distance,
            "changed_pixel_ratio": round(self.changed_pixel_ratio, 6),
            "below_fold_changed_pixel_ratio": (
                round(self.below_fold_changed_pixel_ratio, 6)
                if self.below_fold_changed_pixel_ratio is not None
                else None
            ),
            "masked_area_ratio": round(self.masked_area_ratio, 6),
            "text_similarity": round(self.text_similarity, 6),
            "main_text_similarity": round(self.main_text_similarity, 6),
            "text_simhash_similarity": (
                round(self.text_simhash_similarity, 6)
                if self.text_simhash_similarity is not None
                else None
            ),
            "text_shingle_jaccard": (
                round(self.text_shingle_jaccard, 6)
                if self.text_shingle_jaccard is not None
                else None
            ),
            "dom_similarity": round(self.dom_similarity, 6),
            "dom_pqgram_similarity": (
                round(self.dom_pqgram_similarity, 6)
                if self.dom_pqgram_similarity is not None
                else None
            ),
            "added_external_links_count": len(self.added_external_links),
            "added_scripts_count": len(self.added_scripts),
            "added_iframes_count": len(self.added_iframes),
            "added_inline_scripts_count": len(self.added_inline_script_hashes),
            "added_form_actions_count": len(self.added_form_actions),
            "sri_removed_scripts_count": len(self.sri_removed_scripts),
            "degraded_security_headers_count": len(self.degraded_security_headers),
            "important_links_changed_count": len(self.important_links_changed),
            "plugin_findings_count": len(self.plugin_findings),
            "compared_scope": self.compared_scope,
            "title_changed": self.title_changed,
            "below_fold_change_detected": self.below_fold_change_detected,
        }


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (perceptual fingerprint) of an image."""
    gray = img.convert("L").resize(
        (hash_size + 1, hash_size), resample=Image.Resampling.BILINEAR
    )
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_windowed_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    window_size: int = 16,
    mask: np.ndarray | None = None,
) -> float:
    """Compute mean tiled SSIM on grayscale float arrays in [0, 255]."""
    if img_a.shape != img_b.shape:
        raise ValueError(f"SSIM shape mismatch: {img_a.shape} vs {img_b.shape}")
    h, w = img_a.shape
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    scores: list[float] = []
    for y in range(0, h, window_size):
        y_end = min(y + window_size, h)
        for x in range(0, w, window_size):
            x_end = min(x + window_size, w)
            if mask is not None:
                tile_mask = mask[y:y_end, x:x_end]
                if np.all(tile_mask):
                    continue
                valid = ~tile_mask
                a = img_a[y:y_end, x:x_end][valid]
                b = img_b[y:y_end, x:x_end][valid]
                if a.size < 4:
                    continue
            else:
                a = img_a[y:y_end, x:x_end].ravel()
                b = img_b[y:y_end, x:x_end].ravel()

            mu_a = float(np.mean(a))
            mu_b = float(np.mean(b))
            var_a = float(np.var(a))
            var_b = float(np.var(b))
            cov_ab = float(np.mean((a - mu_a) * (b - mu_b)))
            num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
            den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
            if den > 0:
                scores.append(num / den)

    if not scores:
        return 1.0
    return float(max(min(sum(scores) / len(scores), 1.0), -1.0))


def _build_mask(
    height: int,
    width: int,
    rects: tuple[Rect, ...],
) -> tuple[np.ndarray, float]:
    mask = np.zeros((height, width), dtype=bool)
    for r in rects:
        x0 = max(0, min(width, int(math.floor(r.x))))
        y0 = max(0, min(height, int(math.floor(r.y))))
        x1 = max(0, min(width, int(math.ceil(r.x + r.width))))
        y1 = max(0, min(height, int(math.ceil(r.y + r.height))))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    ratio = float(np.mean(mask)) if mask.size else 0.0
    return mask, ratio


def _align_images(base_img: Image.Image, curr_img: Image.Image) -> tuple[Image.Image, Image.Image]:
    b = base_img.convert("RGB")
    c = curr_img.convert("RGB")
    if b.size == c.size:
        return b, c
    target_w = min(b.width, c.width)
    target_h = min(b.height, c.height)
    # Pad/crop to common canvas height while preserving top-left coordinates.
    canvas_w = max(b.width, c.width)
    canvas_h = max(b.height, c.height)
    b_pad = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    c_pad = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    b_pad.paste(b, (0, 0))
    c_pad.paste(c, (0, 0))
    _ = (target_w, target_h)
    return b_pad, c_pad


def _changed_regions_and_ratio(
    base_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    pixel_delta_threshold: float = 18.0,
    tile_size: int = 32,
) -> tuple[float, list[dict[str, int]], np.ndarray]:
    diff = np.max(np.abs(base_rgb.astype(np.int16) - curr_rgb.astype(np.int16)), axis=2)
    changed = (diff > pixel_delta_threshold) & (~mask)
    valid_count = int(np.sum(~mask))
    ratio = float(np.sum(changed)) / valid_count if valid_count > 0 else 0.0

    h, w = changed.shape
    regions: list[dict[str, int]] = []
    for y in range(0, h, tile_size):
        ye = min(y + tile_size, h)
        for x in range(0, w, tile_size):
            xe = min(x + tile_size, w)
            tile = changed[y:ye, x:xe]
            if float(np.mean(tile)) >= 0.05:
                regions.append({"x": x, "y": y, "width": xe - x, "height": ye - y})
                if len(regions) >= 50:
                    break
        if len(regions) >= 50:
            break
    return ratio, regions, changed


def build_diff_image(
    base_img: Image.Image,
    curr_img: Image.Image,
    changed_mask: np.ndarray,
    ignored_mask: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Create side-highlighted visual diff image."""
    base_aligned, curr_aligned = _align_images(base_img, curr_img)
    curr_arr = np.asarray(curr_aligned, dtype=np.uint8).copy()

    # Dim unchanged slightly, highlight changed pixels in bright red-orange.
    unchanged = (~changed_mask) & (~ignored_mask)
    curr_arr[unchanged] = (curr_arr[unchanged].astype(np.float32) * 0.72 + 40).clip(0, 255).astype(np.uint8)
    curr_arr[changed_mask] = np.array([235, 64, 52], dtype=np.uint8)

    # Tint ignored dynamic regions subtly blue-gray.
    if np.any(ignored_mask):
        curr_arr[ignored_mask] = (
            curr_arr[ignored_mask].astype(np.float32) * 0.55 + np.array([50, 90, 140]) * 0.45
        ).clip(0, 255).astype(np.uint8)

    out = Image.fromarray(curr_arr, mode="RGB")
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, out.width - 1, 24], fill=(17, 24, 39))
    draw.text((8, 6), "DIFF OVERLAY (red=changed, blue=ignored)", fill=(243, 244, 246))

    # Write atomically via caller or helper
    _ = base_aligned
    out_path = Path(output_path)
    out.save(out_path, format="PNG")
    return out_path


def normalize_text(text: str) -> str:
    return " ".join((text or "").split()).strip()


def sequence_similarity(a: str, b: str) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if na == nb:
        return 1.0
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return float(difflib.SequenceMatcher(None, na, nb).ratio())


def extract_dom_signature(html_content: str) -> str:
    """Build normalized structural DOM skeleton (tag hierarchy, no text values)."""
    soup = BeautifulSoup(html_content or "", "html.parser")
    tokens: list[str] = []
    for tag in soup.find_all(True):
        if tag.name in {"script", "style", "noscript", "svg", "path"}:
            continue
        cls = tag.get("class") or []
        role = tag.get("role") or ""
        marker = f"{tag.name}"
        if role:
            marker += f"[role={role}]"
        if cls:
            first_cls = sorted(str(c) for c in cls)[:2]
            marker += f".{'.'.join(first_cls)}"
        tokens.append(marker)
        if len(tokens) >= 400:
            break
    return " ".join(tokens)


def is_external_url(url: str, target_host: str, trusted_domains: tuple[str, ...] = ()) -> bool:
    if not url or url.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
        return False
    from urllib.parse import urlsplit

    host = (urlsplit(url).hostname or "").lower()
    if not host:
        return False
    if host == target_host.lower():
        return False
    if trusted_domains and host_matches_allowlist(host, trusted_domains):
        return False
    return True


def _link_matches_patterns(url: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        if not pat:
            continue
        if pat in url:
            return True
        try:
            if re.search(pat, url, re.IGNORECASE):
                return True
        except re.error:
            continue
    return False


def compare_snapshots(
    *,
    baseline_viewport_path: str | Path,
    current_viewport_path: str | Path,
    baseline_full_path: str | Path | None,
    current_full_path: str | Path | None,
    baseline_snapshot: PageSnapshot,
    current_snapshot: PageSnapshot,
    max_mask_area_ratio: float = 0.25,
    ssim_below_fold_review_max: float = 0.95,
    important_link_patterns: tuple[str, ...] = (),
    current_capture_reason_codes: tuple[str, ...] = (),
    diff_output_path: str | Path | None = None,
    detector_registry: DetectorRegistry | None = None,
) -> DiffMetrics:
    """Compare baseline and current captures across visual, text, DOM, and resource signals."""
    with Image.open(baseline_viewport_path) as b_vp_raw, Image.open(current_viewport_path) as c_vp_raw:
        b_vp, c_vp = _align_images(b_vp_raw, c_vp_raw)

    h, w = b_vp.height, b_vp.width
    combined_rects = baseline_snapshot.ignored_rects_viewport + current_snapshot.ignored_rects_viewport
    vp_mask, masked_ratio = _build_mask(h, w, combined_rects)
    mask_cap_exceeded = masked_ratio > max_mask_area_ratio

    b_gray = np.asarray(b_vp.convert("L"), dtype=np.float32)
    c_gray = np.asarray(c_vp.convert("L"), dtype=np.float32)
    vp_ssim = compute_windowed_ssim(b_gray, c_gray, mask=None if mask_cap_exceeded else vp_mask)

    # Zero out masked areas before perceptual hash only when mask is within cap.
    b_for_hash = b_vp.copy()
    c_for_hash = c_vp.copy()
    if not mask_cap_exceeded and np.any(vp_mask):
        ba = np.asarray(b_for_hash).copy()
        ca = np.asarray(c_for_hash).copy()
        ba[vp_mask] = 128
        ca[vp_mask] = 128
        b_for_hash = Image.fromarray(ba, mode="RGB")
        c_for_hash = Image.fromarray(ca, mode="RGB")
    phash_dist = hamming_distance(compute_dhash(b_for_hash), compute_dhash(c_for_hash))

    b_rgb = np.asarray(b_vp, dtype=np.uint8)
    c_rgb = np.asarray(c_vp, dtype=np.uint8)
    effective_mask = np.zeros((h, w), dtype=bool) if mask_cap_exceeded else vp_mask
    ms_ssim_val = compute_msssim(b_rgb, c_rgb, mask=None if mask_cap_exceeded else vp_mask)
    color_jsd_val = compute_color_histogram_jsd(
        b_rgb, c_rgb, mask=None if mask_cap_exceeded else vp_mask
    )
    changed_ratio, changed_regions, changed_mask = _changed_regions_and_ratio(
        b_rgb, c_rgb, effective_mask
    )

    # Below-the-fold comparison using full-page images when available.
    below_fold_ssim: float | None = None
    below_fold_changed_ratio: float | None = None
    has_below_fold = False
    below_fold_change_detected = False
    compared_scope = "FULL_PAGE"
    missing_coverage_reasons: list[str] = []

    baseline_expects_below_fold = (
        baseline_snapshot.full_page_height > (baseline_snapshot.viewport_height or h) + 16
        and bool(baseline_full_path)
        and Path(baseline_full_path).exists()
    )
    current_full_ok = bool(current_full_path) and Path(current_full_path).exists()
    trunc_reasons = [
        r
        for r in current_capture_reason_codes
        if r in {"FULL_PAGE_IMAGE_CAP_EXCEEDED", "FULL_PAGE_TRUNCATED"}
    ]
    if current_snapshot.full_page_truncated and "FULL_PAGE_TRUNCATED" not in trunc_reasons:
        trunc_reasons.append("FULL_PAGE_TRUNCATED")

    if baseline_expects_below_fold and (not current_full_ok or trunc_reasons):
        compared_scope = "VIEWPORT_ONLY"
        missing_coverage_reasons.append("BELOW_FOLD_UNCHECKED")
        missing_coverage_reasons.extend(trunc_reasons)
    elif baseline_full_path and current_full_ok and Path(baseline_full_path).exists():
        with Image.open(baseline_full_path) as bf_raw, Image.open(current_full_path) as cf_raw:
            full_height_changed = abs(bf_raw.height - cf_raw.height) > 8
            bf_a, cf_a = _align_images(bf_raw, cf_raw)
        fold_y = min(baseline_snapshot.viewport_height or h, current_snapshot.viewport_height or h, bf_a.height)
        if bf_a.height > fold_y + 16:
            has_below_fold = True
            bf_crop = bf_a.crop((0, fold_y, bf_a.width, bf_a.height))
            cf_crop = cf_a.crop((0, fold_y, cf_a.width, cf_a.height))
            bf_gray = np.asarray(bf_crop.convert("L"), dtype=np.float32)
            cf_gray = np.asarray(cf_crop.convert("L"), dtype=np.float32)
            below_fold_ssim = compute_windowed_ssim(bf_gray, cf_gray)
            bf_ratio, _, _ = _changed_regions_and_ratio(
                np.asarray(bf_crop, dtype=np.uint8),
                np.asarray(cf_crop, dtype=np.uint8),
                np.zeros((bf_crop.height, bf_crop.width), dtype=bool),
            )
            below_fold_changed_ratio = bf_ratio
            if below_fold_ssim < ssim_below_fold_review_max or bf_ratio > 0.005 or full_height_changed:
                below_fold_change_detected = True

    if diff_output_path is not None:
        build_diff_image(b_vp, c_vp, changed_mask, effective_mask, diff_output_path)

    title_changed = normalize_text(baseline_snapshot.title) != normalize_text(
        current_snapshot.title
    )
    text_sim = sequence_similarity(baseline_snapshot.visible_text, current_snapshot.visible_text)
    main_text_sim = sequence_similarity(
        baseline_snapshot.main_text or baseline_snapshot.visible_text,
        current_snapshot.main_text or current_snapshot.visible_text,
    )
    dom_sim = sequence_similarity(baseline_snapshot.dom_signature, current_snapshot.dom_signature)
    dom_pqgram_sim: float | None = None
    if baseline_snapshot.dom_pqgrams or current_snapshot.dom_pqgrams:
        dom_pqgram_sim = compute_pqgram_similarity(
            baseline_snapshot.dom_pqgrams,
            current_snapshot.dom_pqgrams,
        )

    base_sh = compute_simhash(baseline_snapshot.visible_text)
    curr_sh = compute_simhash(current_snapshot.visible_text)
    text_simhash_sim = simhash_similarity(base_sh, curr_sh)
    text_shingle_jacc = compute_shingle_jaccard(
        baseline_snapshot.visible_text,
        current_snapshot.visible_text,
    )

    sc_diff = compare_supply_chain(baseline_snapshot, current_snapshot)
    plugin_findings: tuple[SignalFinding, ...] = ()
    if detector_registry is not None:
        det_ctx = DetectorContext(
            baseline_snapshot=baseline_snapshot,
            current_snapshot=current_snapshot,
            baseline_viewport_rgb=b_rgb,
            current_viewport_rgb=c_rgb,
            viewport_mask=effective_mask,
        )
        plugin_findings = tuple(detector_registry.run_all(det_ctx))

    base_links = set(baseline_snapshot.links)
    curr_links = set(current_snapshot.links)
    raw_added_links = curr_links - base_links
    raw_removed_links = base_links - curr_links
    added_links = tuple(sorted(redact_url(u) for u in raw_added_links)[:30])
    removed_links = tuple(sorted(redact_url(u) for u in raw_removed_links)[:30])

    important_changed_raw = sorted(
        u
        for u in (raw_added_links | raw_removed_links)
        if important_link_patterns and _link_matches_patterns(u, important_link_patterns)
    )
    important_links_changed = tuple(redact_url(u) for u in important_changed_raw[:30])

    base_ext = set(baseline_snapshot.external_links)
    curr_ext = set(current_snapshot.external_links)
    added_ext = tuple(sorted(redact_url(u) for u in (curr_ext - base_ext))[:30])

    base_scripts = set(baseline_snapshot.script_srcs)
    curr_scripts = set(current_snapshot.script_srcs)
    added_scripts = tuple(sorted(redact_url(u) for u in (curr_scripts - base_scripts))[:30])

    base_iframes = set(baseline_snapshot.iframe_srcs)
    curr_iframes = set(current_snapshot.iframe_srcs)
    added_iframes = tuple(sorted(redact_url(u) for u in (curr_iframes - base_iframes))[:30])

    base_kw = set(m.group(0).lower() for m in SUSPICIOUS_DEFACE_KEYWORDS.finditer(baseline_snapshot.visible_text))
    curr_kw = set(m.group(0).lower() for m in SUSPICIOUS_DEFACE_KEYWORDS.finditer(current_snapshot.visible_text))
    added_kw = tuple(sorted(curr_kw - base_kw))

    diff_summary = {
        "title_before": normalize_text(baseline_snapshot.title)[:160],
        "title_after": normalize_text(current_snapshot.title)[:160],
        "text_preview_before": normalize_text(baseline_snapshot.visible_text)[:280],
        "text_preview_after": normalize_text(current_snapshot.visible_text)[:280],
        "added_external_links": list(added_ext[:15]),
        "added_scripts": list(added_scripts[:15]),
        "added_iframes": list(added_iframes[:15]),
        "added_links": list(added_links[:15]),
        "removed_links": list(removed_links[:15]),
        "important_links_changed": list(important_links_changed[:15]),
        "added_inline_script_hashes": list(sc_diff.added_inline_script_hashes[:15]),
        "added_form_actions": list(sc_diff.added_form_actions[:15]),
        "sri_removed_scripts": list(sc_diff.sri_removed_scripts[:15]),
        "degraded_security_headers": list(sc_diff.degraded_security_headers),
        "ms_ssim": round(ms_ssim_val, 6),
        "color_jsd": round(color_jsd_val, 6),
        "dom_pqgram_similarity": round(dom_pqgram_sim, 6) if dom_pqgram_sim is not None else None,
        "text_simhash_similarity": round(text_simhash_sim, 6),
        "text_shingle_jaccard": round(text_shingle_jacc, 6),
        "plugin_findings": [f.to_dict() for f in plugin_findings],
        "compared_scope": compared_scope,
        "missing_coverage_reasons": missing_coverage_reasons,
        "changed_regions_count": len(changed_regions),
        "changed_regions_sample": changed_regions[:10],
        "defacement_keyword_hits_added": list(added_kw),
        "full_page_truncated": current_snapshot.full_page_truncated,
        "below_fold_height_px": max(0, current_snapshot.full_page_height - current_snapshot.viewport_height),
    }

    return DiffMetrics(
        viewport_ssim=vp_ssim,
        below_fold_ssim=below_fold_ssim,
        phash_distance=phash_dist,
        changed_pixel_ratio=changed_ratio,
        below_fold_changed_pixel_ratio=below_fold_changed_ratio,
        masked_area_ratio=masked_ratio,
        mask_cap_exceeded=mask_cap_exceeded,
        title_changed=title_changed,
        text_similarity=text_sim,
        main_text_similarity=main_text_sim,
        dom_similarity=dom_sim,
        added_links=added_links,
        removed_links=removed_links,
        added_external_links=added_ext,
        added_scripts=added_scripts,
        added_iframes=added_iframes,
        changed_regions=changed_regions,
        defacement_keyword_hits_added=added_kw,
        below_fold_change_detected=below_fold_change_detected,
        has_below_fold=has_below_fold,
        important_links_changed=important_links_changed,
        compared_scope=compared_scope,
        missing_coverage_reasons=tuple(missing_coverage_reasons),
        ms_ssim=ms_ssim_val,
        color_jsd=color_jsd_val,
        dom_pqgram_similarity=dom_pqgram_sim,
        text_simhash_similarity=text_simhash_sim,
        text_shingle_jaccard=text_shingle_jacc,
        added_inline_script_hashes=sc_diff.added_inline_script_hashes,
        added_form_actions=sc_diff.added_form_actions,
        sri_removed_scripts=sc_diff.sri_removed_scripts,
        degraded_security_headers=sc_diff.degraded_security_headers,
        plugin_findings=plugin_findings,
        diff_summary=diff_summary,
    )
