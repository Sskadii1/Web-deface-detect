"""Unit and integration tests for academic detector upgrades, calibration, plugins, and evaluation harness."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from web_deface_detect.calibration import (
    SplitConformalClassifier,
    apply_temperature_scaling,
    compute_ece,
    fit_temperature,
)
from web_deface_detect.compare import PageSnapshot, Rect, compare_snapshots
from web_deface_detect.config import MLConfig, ThresholdsConfig, parse_config_dict
from web_deface_detect.decision import evaluate_diff
from web_deface_detect.detectors import (
    DetectorContext,
    DetectorRegistry,
    SignalFinding,
    SupplyChainDetector,
    compare_supply_chain,
    compute_color_histogram_jsd,
    compute_msssim,
    compute_pqgram_distance,
    compute_pqgram_similarity,
    compute_shingle_jaccard,
    compute_simhash,
    extract_dom_pqgrams,
    extract_security_headers,
    extract_supply_chain_artifacts,
    simhash_distance,
    simhash_similarity,
)
from web_deface_detect.engine import snapshot_from_dict, snapshot_to_dict
from web_deface_detect.eval_harness import LeakageError, evaluate_dataset
from web_deface_detect.incidents import HIGH_RISK_REVIEW_REASONS
from web_deface_detect.ml import MLAdapter, ONNXModelBackend, evaluate_raw_logits


def _make_solid_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 96)) -> Path:
    img = Image.new("RGB", size, color)
    img.save(path, format="PNG")
    return path


def _base_snapshot(**overrides: object) -> PageSnapshot:
    defaults: dict[str, object] = {
        "title": "Portal Home",
        "visible_text": "Welcome to the official portal home page with trusted content.",
        "main_text": "Welcome to the official portal home page with trusted content.",
        "dom_signature": "html body main h1 p",
        "links": ("https://example.org/about",),
        "external_links": (),
        "script_srcs": ("https://example.org/app.js",),
        "iframe_srcs": (),
        "full_page_height": 720,
        "viewport_height": 720,
    }
    defaults.update(overrides)
    return PageSnapshot(**defaults)  # type: ignore[arg-type]


# ---- 1. DOM pq-gram distance (Augsten et al., ACM TODS 2010) ----


def test_dom_pqgram_identical_symmetry_and_sensitivity() -> None:
    html_base = """
    <html><body>
      <header><nav><a href="/">Home</a></nav></header>
      <main><article><h1>News</h1><p>Original text one</p><p>Original text two</p></article></main>
      <footer><p>Copyright</p></footer>
    </body></html>
    """
    html_with_script_and_text_change = """
    <html><body>
      <script>console.log('dynamic');</script>
      <style>.x { color: red; }</style>
      <header><nav><a href="/">Home</a></nav></header>
      <main><article><h1>Different Headline</h1><p>Updated text one</p><p>Updated text two</p></article></main>
      <footer><p>Copyright 2026</p></footer>
    </body></html>
    """
    html_banner = """
    <html><body>
      <div class="banner"><p>Notice</p></div>
      <header><nav><a href="/">Home</a></nav></header>
      <main><article><h1>News</h1><p>Original text one</p><p>Original text two</p></article></main>
      <footer><p>Copyright</p></footer>
    </body></html>
    """
    html_takeover = "<html><body><div><h1>HACKED</h1></div></body></html>"

    p_base = extract_dom_pqgrams(html_base)
    p_noise = extract_dom_pqgrams(html_with_script_and_text_change)
    p_banner = extract_dom_pqgrams(html_banner)
    p_takeover = extract_dom_pqgrams(html_takeover)

    assert len(p_base) > 0
    assert compute_pqgram_similarity(p_base, p_base) == 1.0
    assert compute_pqgram_distance(p_base, p_base) == 0.0
    # Text + <script>/<style> noise does not alter structural pq-gram profile
    assert compute_pqgram_similarity(p_base, p_noise) == 1.0

    # Symmetry & bounds
    d_ab = compute_pqgram_distance(p_base, p_banner)
    d_ba = compute_pqgram_distance(p_banner, p_base)
    assert math.isclose(d_ab, d_ba)
    assert 0.0 < d_ab < 1.0

    # Minor banner insert must remain much closer than full takeover
    s_banner = compute_pqgram_similarity(p_base, p_banner)
    s_takeover = compute_pqgram_similarity(p_base, p_takeover)
    assert s_banner > s_takeover
    assert s_takeover < 0.5


# ---- 2. MS-SSIM & RGB Color Histogram JSD ----


def test_msssim_and_color_jsd_properties() -> None:
    rng = np.random.default_rng(42)
    base_rgb = rng.integers(30, 220, size=(96, 128, 3), dtype=np.uint8)

    # Identical image
    assert math.isclose(compute_msssim(base_rgb, base_rgb), 1.0, abs_tol=1e-6)
    assert math.isclose(compute_color_histogram_jsd(base_rgb, base_rgb), 0.0, abs_tol=1e-6)

    # Localized change inside ignore mask should leave MS-SSIM=1.0 and JSD=0.0
    masked_change = base_rgb.copy()
    masked_change[10:30, 10:40] = np.array([255, 0, 0], dtype=np.uint8)
    mask = np.zeros((96, 128), dtype=bool)
    mask[10:30, 10:40] = True
    assert math.isclose(compute_msssim(base_rgb, masked_change, mask=mask), 1.0, abs_tol=1e-6)
    assert math.isclose(compute_color_histogram_jsd(base_rgb, masked_change, mask=mask), 0.0, abs_tol=1e-6)

    # Chromatic shift detection (solid white vs solid bright red)
    blue_img = np.full((96, 128, 3), [20, 40, 200], dtype=np.uint8)
    red_img = np.full((96, 128, 3), [220, 30, 20], dtype=np.uint8)
    jsd_shift = compute_color_histogram_jsd(blue_img, red_img)
    assert 0.8 <= jsd_shift <= 1.0

    # Multi-scale degradation strictly decreases MS-SSIM
    heavily_changed = 255 - base_rgb
    assert compute_msssim(base_rgb, heavily_changed) < 0.25


# ---- 3. Charikar SimHash & k-shingle Jaccard ----


def test_text_simhash_reordering_stability_vs_replacement() -> None:
    base_text = (
        "National cyber defense center provides incident response advisories "
        "security bulletins network telemetry reports and verified portal updates "
        "for enterprise operators across all regional monitoring teams"
    )
    minor_reordered = (
        "For enterprise operators across all regional monitoring teams "
        "national cyber defense center provides incident response advisories "
        "security bulletins network telemetry reports and verified portal updates"
    )
    replaced_text = (
        "Owned and defaced by phantom crew leave bitcoin wallet address here "
        "your database has been dumped and uploaded to external forums tonight"
    )

    h_base = compute_simhash(base_text)
    h_reord = compute_simhash(minor_reordered)
    h_repl = compute_simhash(replaced_text)

    # Deterministic
    assert h_base == compute_simhash(base_text)
    assert simhash_distance(h_base, h_base) == 0
    assert simhash_similarity(h_base, h_base) == 1.0

    # Reordered sentences remain much closer than full takeover replacement
    assert simhash_similarity(h_base, h_reord) > simhash_similarity(h_base, h_repl)
    assert compute_shingle_jaccard(base_text, base_text) == 1.0
    assert compute_shingle_jaccard(base_text, minor_reordered) > 0.75
    assert compute_shingle_jaccard(base_text, replaced_text) == 0.0


# ---- 4. Supply-chain & security header drift (even at SSIM=1.0) ----


@pytest.mark.parametrize(
    ("mutated_kwargs", "expected_reason", "expect_high_risk"),
    [
        (
            {"inline_script_hashes": ("deadbeef" * 8,)},
            "INLINE_SCRIPT_ADDED",
            True,
        ),
        (
            {"form_actions": ("https://evil.example/steal",)},
            "FORM_ACTION_CHANGED",
            True,
        ),
        (
            {"script_sri": ()},
            "SCRIPT_SRI_REMOVED",
            True,
        ),
        (
            {
                "security_headers": (
                    ("content-security-policy", "default-src 'self' 'unsafe-inline'"),
                    ("strict-transport-security", "max-age=0"),
                    ("x-frame-options", "SAMEORIGIN"),
                )
            },
            "SECURITY_HEADER_DEGRADED",
            False,
        ),
    ],
)
def test_supply_chain_forces_review_at_ssim_1(
    tmp_path: Path,
    mutated_kwargs: dict[str, object],
    expected_reason: str,
    expect_high_risk: bool,
) -> None:
    img_a = _make_solid_png(tmp_path / "a.png", (240, 240, 240))
    img_b = _make_solid_png(tmp_path / "b.png", (240, 240, 240))

    base_snap = _base_snapshot(
        script_srcs=("https://cdn.example/lib.js",),
        script_sri=(("https://cdn.example/lib.js", "sha384-abc123"),),
        form_actions=("https://example.org/login",),
        security_headers=(
            ("content-security-policy", "default-src 'self'"),
            ("strict-transport-security", "max-age=31536000; includeSubDomains"),
            ("x-frame-options", "DENY"),
        ),
    )
    curr_overrides: dict[str, object] = {
        "script_srcs": ("https://cdn.example/lib.js",),
        "script_sri": (("https://cdn.example/lib.js", "sha384-abc123"),),
        "form_actions": ("https://example.org/login",),
        "security_headers": (
            ("content-security-policy", "default-src 'self'"),
            ("strict-transport-security", "max-age=31536000; includeSubDomains"),
            ("x-frame-options", "DENY"),
        ),
    }
    curr_overrides.update(mutated_kwargs)
    curr_snap = _base_snapshot(**curr_overrides)

    metrics = compare_snapshots(
        baseline_viewport_path=img_a,
        current_viewport_path=img_b,
        baseline_full_path=None,
        current_full_path=None,
        baseline_snapshot=base_snap,
        current_snapshot=curr_snap,
    )
    assert math.isclose(metrics.viewport_ssim, 1.0, abs_tol=1e-6)
    decision = evaluate_diff(
        metrics=metrics,
        thresholds=ThresholdsConfig(),
        baseline_id="bl_test",
        ml_status="DISABLED",
    )
    assert decision.content_verdict == "REVIEW"
    assert expected_reason in decision.reason_codes
    if expect_high_risk:
        assert expected_reason in HIGH_RISK_REVIEW_REASONS


def test_supply_chain_html_and_header_extraction() -> None:
    html = """
    <html><body>
      <script src="https://cdn.example/app.js?token=secret123" integrity="sha384-xyz"></script>
      <script>window.a = 1;  window.b = 2;</script>
      <form action="/submit?sid=hidden"></form>
    </body></html>
    """
    art = extract_supply_chain_artifacts(html, base_url="https://example.org/home")
    assert len(art.inline_script_hashes) == 1
    assert any("submit" in act for act in art.form_actions)
    assert all("hidden" not in act for act in art.form_actions)
    assert len(art.script_sri) == 1
    assert "secret123" not in art.script_sri[0][0]
    assert art.script_sri[0][1] == "sha384-xyz"

    hdrs = extract_security_headers(
        {
            "Content-Security-Policy": "default-src 'self'",
            "Strict-Transport-Security": "max-age=31536000",
            "X-Frame-Options": "DENY",
            "Server": "nginx",
        }
    )
    assert dict(hdrs) == {
        "content-security-policy": "default-src 'self'",
        "strict-transport-security": "max-age=31536000",
        "x-frame-options": "DENY",
    }

    # SupplyChainDetector plugin wrapper matches direct diff
    det = SupplyChainDetector()
    base = _base_snapshot()
    curr = _base_snapshot(inline_script_hashes=("abcd" * 16,))
    findings = det.detect(DetectorContext(baseline_snapshot=base, current_snapshot=curr))
    assert len(findings) == 1
    assert findings[0].reason_code == "INLINE_SCRIPT_ADDED"
    assert len(compare_supply_chain(base, curr).findings) == 1


# ---- 5. Snapshot backward compatibility ----


def test_legacy_snapshot_dict_deserializes_with_safe_defaults() -> None:
    legacy_dict = {
        "title": "Legacy",
        "visible_text": "Hello legacy baseline",
        "main_text": "Hello legacy baseline",
        "dom_signature": "html body p",
        "links": [],
        "external_links": [],
        "script_srcs": [],
        "iframe_srcs": [],
        "ignored_rects_viewport": [{"x": 0, "y": 0, "width": 10, "height": 10}],
        "ignored_rects_full": [],
        "full_page_truncated": False,
        "full_page_height": 720,
        "viewport_height": 720,
    }
    snap = snapshot_from_dict(legacy_dict)
    assert snap.dom_pqgrams == ()
    assert snap.inline_script_hashes == ()
    assert snap.form_actions == ()
    assert snap.script_sri == ()
    assert snap.security_headers == ()
    assert snap.ignored_rects_viewport == (Rect(x=0, y=0, width=10, height=10),)

    roundtrip = snapshot_from_dict(snapshot_to_dict(snap))
    assert roundtrip == snap


# ---- 6. Calibration & Split Conformal Prediction ----


def test_temperature_scaling_reduces_ece_on_overconfident_logits() -> None:
    rng = np.random.default_rng(7)
    n = 400
    labels = rng.integers(0, 2, size=n)
    # Create overconfident logits (~80% accurate, extreme magnitude)
    logits = np.zeros((n, 2), dtype=np.float64)
    for i, y in enumerate(labels):
        correct = rng.random() < 0.80
        pred = int(y) if correct else 1 - int(y)
        logits[i, pred] = 6.0
        logits[i, 1 - pred] = -6.0

    raw_probs = apply_temperature_scaling(logits, 1.0)
    ece_before = compute_ece(raw_probs, labels)
    temp = fit_temperature(logits[:200], labels[:200])
    cal_probs = apply_temperature_scaling(logits[200:], temp)
    ece_after = compute_ece(cal_probs, labels[200:])

    assert temp > 1.5
    assert ece_after < ece_before
    assert ece_after < 0.12


def test_split_conformal_coverage_and_abstention() -> None:
    rng = np.random.default_rng(11)
    n_cal = 200
    n_test = 200
    cal_labels = rng.integers(0, 2, size=n_cal)
    test_labels = rng.integers(0, 2, size=n_test)

    def _noisy_probs(y: np.ndarray) -> np.ndarray:
        out = np.zeros((y.shape[0], 2), dtype=np.float64)
        for i, lbl in enumerate(y):
            p_true = float(rng.uniform(0.35, 0.98))
            out[i, int(lbl)] = p_true
            out[i, 1 - int(lbl)] = 1.0 - p_true
        return out

    cal_probs = _noisy_probs(cal_labels)
    test_probs = _noisy_probs(test_labels)

    cp = SplitConformalClassifier(alpha=0.10)
    qhat = cp.fit(cal_probs, cal_labels)
    assert 0.0 <= qhat <= 1.0

    cov, abst = cp.empirical_coverage(test_probs, test_labels)
    assert cov >= 0.82  # finite-sample around 1 - alpha = 0.90
    assert 0.0 <= abst <= 1.0

    # Ambiguous probability vector -> ML_CONFORMAL_AMBIGUOUS
    cp_amb = SplitConformalClassifier(alpha=0.05, qhat=0.6)
    pset, should_abstain, reason = cp_amb.classify_with_abstention([0.5, 0.5])
    assert pset == [0, 1]
    assert should_abstain is True
    assert reason == "ML_CONFORMAL_AMBIGUOUS"

    # Empty prediction set -> ML_CONFORMAL_EMPTY
    cp_empty = SplitConformalClassifier(alpha=0.05, qhat=0.2)
    pset_e, abst_e, reason_e = cp_empty.classify_with_abstention([0.5, 0.5])
    assert pset_e == []
    assert abst_e is True
    assert reason_e == "ML_CONFORMAL_EMPTY"


def test_ml_evaluate_raw_logits_with_temperature_and_conformal() -> None:
    cfg = MLConfig(
        enabled=True,
        mode="observe",
        expected_num_outputs=5,
        labels_verified=True,
        temperature=4.0,
        conformal_alpha=0.05,
        conformal_qhat=0.90,
    )
    res = evaluate_raw_logits([[1.0, 1.2, -10.0, -10.0, -10.0]], cfg)
    assert res.ml_status == "ABSTAIN"
    assert "ML_CONFORMAL_AMBIGUOUS" in res.reason_codes
    assert res.ml_voting is False
    assert res.temperature == 4.0
    assert res.conformal_set is not None and len(res.conformal_set) >= 2


def test_onnx_backend_and_config_validation(tmp_path: Path) -> None:
    cfg = parse_config_dict(
        {
            "targets": [{"id": "t1", "url": "https://example.org"}],
            "ml": {
                "enabled": False,
                "mode": "observe",
                "backend": "onnx",
                "temperature": 2.5,
                "conformal_alpha": 0.1,
                "conformal_qhat": 0.65,
            },
        }
    )
    assert cfg.ml.backend == "onnx"
    assert cfg.ml.temperature == 2.5
    assert cfg.ml.conformal_qhat == 0.65

    missing = tmp_path / "missing.onnx"
    adapter = MLAdapter(MLConfig(enabled=True, backend="onnx", model_path=str(missing)))
    st = adapter.check_availability()
    assert st.ml_status == "UNAVAILABLE"
    assert "ML_MODEL_FILE_MISSING" in st.reason_codes
    assert ONNXModelBackend().name == "onnx"


# ---- 7. DetectorRegistry custom plugin propagation & fault isolation ----


def test_detector_registry_plugin_propagation_and_fault_isolation(tmp_path: Path) -> None:
    class CustomHighPlugin:
        name = "custom_brand_alert"

        def detect(self, ctx: DetectorContext) -> list[SignalFinding]:
            if "mirror-phish" in (ctx.current_snapshot.visible_text or ""):
                return [
                    SignalFinding(
                        detector=self.name,
                        reason_code="CUSTOM_PHISH_MIRROR",
                        severity="HIGH",
                        score=0.99,
                        detail="Detected mirror phishing marker",
                    )
                ]
            return []

    class BrokenPlugin:
        name = "broken_plugin"

        def detect(self, ctx: DetectorContext) -> list[SignalFinding]:
            raise RuntimeError("boom")

    registry = DetectorRegistry()
    registry.register(CustomHighPlugin())
    registry.register(BrokenPlugin())
    assert registry.list_detectors() == ["broken_plugin", "custom_brand_alert"]

    img_a = _make_solid_png(tmp_path / "pa.png", (255, 255, 255))
    img_b = _make_solid_png(tmp_path / "pb.png", (255, 255, 255))
    base = _base_snapshot(visible_text="Normal safe portal text")
    curr = _base_snapshot(visible_text="Normal safe portal text mirror-phish")

    metrics = compare_snapshots(
        baseline_viewport_path=img_a,
        current_viewport_path=img_b,
        baseline_full_path=None,
        current_full_path=None,
        baseline_snapshot=base,
        current_snapshot=curr,
        detector_registry=registry,
    )
    reason_codes_from_plugins = {f.reason_code for f in metrics.plugin_findings}
    assert "CUSTOM_PHISH_MIRROR" in reason_codes_from_plugins
    assert "PLUGIN_DETECTOR_ERROR" in reason_codes_from_plugins

    decision = evaluate_diff(
        metrics=metrics,
        thresholds=ThresholdsConfig(),
        baseline_id="bl_p",
        ml_status="DISABLED",
    )
    assert decision.content_verdict == "REVIEW"
    assert "CUSTOM_PHISH_MIRROR" in decision.reason_codes


# ---- 8. Evaluation harness leakage detection, metrics & CLI ----


def _valid_manifest() -> dict[str, object]:
    return {
        "splits": {
            "train": [
                {
                    "sample_id": "tr1",
                    "site_id": "site-train-1",
                    "timestamp_utc": "2026-01-01T00:00:00+00:00",
                    "label": 0,
                    "dhash": "0000000000000000",
                    "baseline_score": 0.05,
                    "ml_logits": [4.0, -4.0],
                },
            ],
            "val": [
                {
                    "sample_id": "v1",
                    "site_id": "site-val-1",
                    "timestamp_utc": "2026-02-01T00:00:00+00:00",
                    "label": 0,
                    "dhash": "000000000000ffff",
                    "baseline_score": 0.1,
                    "ml_logits": [3.5, -3.5],
                },
                {
                    "sample_id": "v2",
                    "site_id": "site-val-2",
                    "timestamp_utc": "2026-02-02T00:00:00+00:00",
                    "label": 1,
                    "dhash": "00000000ffff0000",
                    "baseline_score": 0.9,
                    "ml_logits": [-3.0, 3.0],
                },
                {
                    "sample_id": "v3",
                    "site_id": "site-val-3",
                    "timestamp_utc": "2026-02-03T00:00:00+00:00",
                    "label": 0,
                    "dhash": "0000ffff00000000",
                    "baseline_score": 0.2,
                    "ml_logits": [2.5, -2.5],
                },
                {
                    "sample_id": "v4",
                    "site_id": "site-val-4",
                    "timestamp_utc": "2026-02-04T00:00:00+00:00",
                    "label": 1,
                    "dhash": "ffff000000000000",
                    "baseline_score": 0.85,
                    "ml_logits": [-2.5, 2.5],
                },
            ],
            "test": [
                {
                    "sample_id": "te1",
                    "site_id": "site-test-1",
                    "timestamp_utc": "2026-03-01T00:00:00+00:00",
                    "label": 0,
                    "dhash": "f0f0f0f0f0f0f0f0",
                    "baseline_score": 0.12,
                    "ml_logits": [3.0, -3.0],
                    "detection_latency_ms": 1200,
                },
                {
                    "sample_id": "te2",
                    "site_id": "site-test-2",
                    "timestamp_utc": "2026-03-02T00:00:00+00:00",
                    "label": 1,
                    "dhash": "0f0f0f0f0f0f0f0f",
                    "baseline_score": 0.88,
                    "ml_logits": [-3.2, 3.2],
                    "detection_latency_ms": 1500,
                },
            ],
        }
    }


def test_eval_harness_site_overlap_and_dhash_leakage(tmp_path: Path) -> None:
    m_site = _valid_manifest()
    m_site["splits"]["test"][0]["site_id"] = "site-val-1"  # type: ignore[index]
    p_site = tmp_path / "leak_site.json"
    p_site.write_text(json.dumps(m_site), encoding="utf-8")
    with pytest.raises(LeakageError) as exc_site:
        evaluate_dataset(p_site)
    assert exc_site.value.reason_code == "SPLIT_LEAKAGE_DETECTED"

    m_dup = _valid_manifest()
    # Hamming distance 1 from val sample '000000000000ffff'
    m_dup["splits"]["test"][0]["dhash"] = "000000000000fffe"  # type: ignore[index]
    p_dup = tmp_path / "leak_dup.json"
    p_dup.write_text(json.dumps(m_dup), encoding="utf-8")
    with pytest.raises(LeakageError) as exc_dup:
        evaluate_dataset(p_dup)
    assert exc_dup.value.reason_code == "SPLIT_LEAKAGE_DETECTED"


def test_eval_harness_metrics_and_cli(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    out_path = tmp_path / "report.json"
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    report = evaluate_dataset(manifest_path, alpha=0.05)
    assert report["leakage_checks"]["site_disjoint"] is True
    assert report["calibration"]["enabled"] is True
    for mode in ("baseline_only", "ml_only", "hybrid"):
        m = report["modes"][mode]
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["false_positives_per_site_day"] == 0.0
        assert m["detection_latency_ms"]["mean_ms"] == 1350.0
    assert report["modes"]["ml_only"]["ece"] is not None
    assert report["modes"]["ml_only"]["conformal_coverage"] is not None

    # CLI end-to-end check
    proc = subprocess.run(
        [
            sys.executable,
            "checker.py",
            "evaluate",
            "--manifest",
            str(manifest_path),
            "--output",
            str(out_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_path.exists()
    parsed = json.loads(proc.stdout)
    assert parsed["modes"]["hybrid"]["f1"] == 1.0
