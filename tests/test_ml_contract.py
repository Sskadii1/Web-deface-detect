"""Synthetic unit tests for the ML contract (NO TensorFlow required)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from web_deface_detect.config import MLConfig
from web_deface_detect.ml import (
    EXPECTED_H5_MAGIC,
    MLAdapter,
    MLStartupError,
    evaluate_raw_logits,
    preprocess_image_for_model,
    stable_softmax,
    verify_h5_header,
)


def _cfg(**kwargs) -> MLConfig:
    return MLConfig(enabled=True, mode="observe", **kwargs)


def test_mandatory_unexplained_class_logits_no_slicing():
    """Mandatory test: [0, 4, 12, 0, 0].

    Full-vector softmax[1] ~= 0.00033534 whereas slicing [:2] would yield 0.98201379.
    Because index 2 is unexplained, result MUST be ABSTAIN.
    """
    logits = np.array([[0.0, 4.0, 12.0, 0.0, 0.0]], dtype=np.float32)

    full_probs = stable_softmax(logits[0])
    sliced_probs = stable_softmax(logits[0, :2])
    assert math.isclose(float(full_probs[1]), 0.00033534, abs_tol=1e-6)
    assert math.isclose(float(sliced_probs[1]), 0.98201379, abs_tol=1e-6)

    res = evaluate_raw_logits(logits, _cfg(labels_verified=True))
    assert res.ml_status == "ABSTAIN"
    assert res.ml_voting is False
    assert "ML_UNEXPLAINED_CLASS_DOMINANT" in res.reason_codes
    assert res.argmax_index == 2
    assert res.softmax_probs is not None
    assert math.isclose(res.softmax_probs[1], 0.00033534, abs_tol=1e-6)


def test_index_0_and_index_1_dominant_unverified_and_verified():
    res0_unv = evaluate_raw_logits([[5.0, 1.0, 0.0, 0.0, 0.0]], _cfg(labels_verified=False))
    assert res0_unv.ml_status == "ABSTAIN"
    assert "ML_LABELS_UNVERIFIED" in res0_unv.reason_codes
    assert res0_unv.argmax_index == 0
    assert res0_unv.predicted_label_hint == "clean"
    assert res0_unv.ml_voting is False

    res1_ver = evaluate_raw_logits([[1.0, 5.0, 0.0, 0.0, 0.0]], _cfg(labels_verified=True))
    assert res1_ver.ml_status == "OBSERVED"
    assert res1_ver.argmax_index == 1
    assert res1_ver.predicted_label_hint == "defaced"
    assert res1_ver.ml_voting is False  # observation-only


def test_tie_yields_abstain():
    res = evaluate_raw_logits([[3.0, 3.0, 0.0, 0.0, 0.0]], _cfg(labels_verified=True))
    assert res.ml_status == "ABSTAIN"
    assert "ML_TIE" in res.reason_codes
    assert res.argmax_index is None


@pytest.mark.parametrize(
    "bad_logits",
    [
        [[float("nan"), 1.0, 0.0, 0.0, 0.0]],
        [[float("inf"), 1.0, 0.0, 0.0, 0.0]],
        [[float("-inf"), 1.0, 0.0, 0.0, 0.0]],
    ],
)
def test_non_finite_logits_yield_error(bad_logits):
    res = evaluate_raw_logits(bad_logits, _cfg())
    assert res.ml_status == "ERROR"
    assert "ML_NON_FINITE_LOGITS" in res.reason_codes


def test_wrong_output_shape_yields_error():
    res = evaluate_raw_logits([[1.0, 2.0]], _cfg())
    assert res.ml_status == "ERROR"
    assert "ML_OUTPUT_SHAPE_MISMATCH" in res.reason_codes


def test_preprocess_preserves_0_255_range_and_rgb_order():
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:, :, 0] = 255  # pure red
    arr[:, :, 1] = 128  # green
    arr[:, :, 2] = 10   # blue
    img = Image.fromarray(arr, mode="RGB")

    tensor, stats = preprocess_image_for_model(img, width=250, height=250)
    assert tensor.shape == (1, 250, 250, 3)
    assert tensor.dtype == np.float32
    assert math.isclose(float(tensor[0, 125, 125, 0]), 255.0, abs_tol=1.0)
    assert math.isclose(float(tensor[0, 125, 125, 1]), 128.0, abs_tol=1.0)
    assert math.isclose(float(tensor[0, 125, 125, 2]), 10.0, abs_tol=1.0)
    assert stats["external_rescale_applied"] is False


def test_disabled_vs_unavailable_and_require_ml(tmp_path: Path):
    disabled = MLAdapter(MLConfig(enabled=False))
    res_dis = disabled.check_availability()
    assert res_dis.ml_status == "DISABLED"

    missing = MLAdapter(_cfg(model_path=str(tmp_path / "does_not_exist.h5"), require_ml=True))
    res_mis = missing.check_availability()
    assert res_mis.ml_status == "UNAVAILABLE"
    assert "ML_MODEL_FILE_MISSING" in res_mis.reason_codes
    with pytest.raises(MLStartupError):
        missing.assert_startup_ready()

    lfs_ptr = tmp_path / "pointer.h5"
    lfs_ptr.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\n", encoding="utf-8")
    ok, code = verify_h5_header(lfs_ptr)
    assert not ok and code == "ML_MODEL_IS_LFS_POINTER"


def test_bad_sha256_and_loader_exception(tmp_path: Path):
    fake_h5 = tmp_path / "fake.h5"
    fake_h5.write_bytes(EXPECTED_H5_MAGIC + b"\x00" * 64)

    bad_hash = MLAdapter(_cfg(model_path=str(fake_h5), expected_sha256="0" * 64))
    res_hash = bad_hash.check_availability()
    assert res_hash.ml_status == "UNAVAILABLE"
    assert "ML_MODEL_SHA256_MISMATCH" in res_hash.reason_codes

    def boom_loader(_path: str):
        raise RuntimeError("corrupt layer config")

    load_err = MLAdapter(_cfg(model_path=str(fake_h5)), loader_fn=boom_loader)
    res_err = load_err.check_availability()
    assert res_err.ml_status == "UNAVAILABLE"
    assert "ML_MODEL_LOAD_FAILED" in res_err.reason_codes


def test_lazy_load_once_per_worker(tmp_path: Path):
    fake_h5 = tmp_path / "fake.h5"
    fake_h5.write_bytes(EXPECTED_H5_MAGIC + b"\x00" * 64)
    calls = {"loads": 0, "predicts": 0}

    def fake_loader(_path: str):
        calls["loads"] += 1

        def pred(_t: np.ndarray) -> np.ndarray:
            calls["predicts"] += 1
            return np.array([[2.0, 0.5, -1.0, 0.0, 0.0]], dtype=np.float32)

        return pred, {"loader": "synthetic"}

    adapter = MLAdapter(_cfg(model_path=str(fake_h5)), loader_fn=fake_loader)
    assert calls["loads"] == 0  # lazy

    img = Image.new("RGB", (64, 64), (100, 150, 200))
    r1 = adapter.predict_image(img)
    r2 = adapter.predict_image(img)
    assert calls["loads"] == 1
    assert calls["predicts"] == 2
    assert r1.raw_logits == r2.raw_logits
    assert r1.ml_status == "ABSTAIN"  # labels_verified=False


def test_h5_layer_allowlist_rejects_lambda_before_tf_load(tmp_path: Path):
    """Ensure legacy HDF5 containing Lambda layer is blocked via h5py before TF load."""
    import json

    import h5py

    bad_h5 = tmp_path / "evil_lambda.h5"
    model_cfg = {
        "class_name": "Sequential",
        "config": {
            "name": "bad_seq",
            "layers": [
                {"class_name": "InputLayer", "config": {"batch_input_shape": [None, 250, 250, 3]}},
                {"class_name": "Lambda", "config": {"name": "exec_payload"}},
            ],
        },
    }
    with h5py.File(bad_h5, "w") as hf:
        hf.attrs["model_config"] = json.dumps(model_cfg)

    adapter = MLAdapter(_cfg(model_path=str(bad_h5)))
    res = adapter.check_availability()
    assert res.ml_status == "UNAVAILABLE"
    assert "ML_UNSAFE_LAYER_CLASS" in res.reason_codes
    assert "Lambda" in (res.detail or "")


def test_ml_extreme_scores_do_not_change_content_verdict():
    """Prove identical content_verdict with ML disabled vs extreme synthetic logits."""
    from web_deface_detect.compare import DiffMetrics
    from web_deface_detect.config import ThresholdsConfig
    from web_deface_detect.decision import evaluate_diff

    metrics = DiffMetrics(
        viewport_ssim=0.999,
        below_fold_ssim=1.0,
        phash_distance=0,
        changed_pixel_ratio=0.0,
        below_fold_changed_pixel_ratio=0.0,
        masked_area_ratio=0.0,
        mask_cap_exceeded=False,
        title_changed=False,
        text_similarity=1.0,
        main_text_similarity=1.0,
        dom_similarity=1.0,
    )
    th = ThresholdsConfig()
    d_disabled = evaluate_diff(
        metrics=metrics, thresholds=th, baseline_id="bl_1", ml_status="DISABLED"
    )
    for extreme_logits in ([[0.0, 100.0, 0.0, 0.0, 0.0]], [[100.0, 0.0, 0.0, 0.0, 0.0]]):
        ml_res = evaluate_raw_logits(extreme_logits, _cfg(labels_verified=False))
        assert ml_res.ml_voting is False
        d_ml = evaluate_diff(
            metrics=metrics,
            thresholds=th,
            baseline_id="bl_1",
            ml_status=ml_res.ml_status,
            ml_reason_codes=ml_res.reason_codes,
        )
        assert d_ml.content_verdict == d_disabled.content_verdict == "UNCHANGED"
        assert d_ml.severity == d_disabled.severity == "NONE"

