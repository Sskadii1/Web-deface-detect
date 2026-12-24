"""Real HDF5 model verification tests (run inside .venv-ml with TensorFlow CPU)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from web_deface_detect.config import MLConfig
from web_deface_detect.ml import KNOWN_UNVERIFIED_SHA256, MLAdapter

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "final_model.h5"


@pytest.mark.real_ml
def test_real_h5_load_and_inference_stability():
    pytest.importorskip("tensorflow")
    assert MODEL_PATH.exists(), f"Missing real model file: {MODEL_PATH}"

    cfg = MLConfig(
        enabled=True,
        mode="observe",
        require_ml=True,
        model_path=str(MODEL_PATH),
        expected_sha256=KNOWN_UNVERIFIED_SHA256,
        input_height=250,
        input_width=250,
        expected_num_outputs=5,
        labels_verified=False,
    )
    adapter = MLAdapter(cfg)
    avail = adapter.check_availability()
    assert avail.ml_status == "OBSERVED", f"Real model load failed: {avail}"
    assert adapter.model_meta["input_shape"] == [None, 250, 250, 3]
    assert adapter.model_meta["output_shape"] == [None, 5]
    assert adapter.model_meta["total_params"] == 7_896_869

    white = Image.new("RGB", (300, 200), (255, 255, 255))
    black = Image.new("RGB", (300, 200), (0, 0, 0))
    rgb_arr = np.zeros((250, 250, 3), dtype=np.uint8)
    rgb_arr[:, :83, 0] = 255
    rgb_arr[:, 83:166, 1] = 255
    rgb_arr[:, 166:, 2] = 255
    rgb_blocks = Image.fromarray(rgb_arr, mode="RGB")

    res_w1 = adapter.predict_image(white)
    res_w2 = adapter.predict_image(white)
    res_b = adapter.predict_image(black)
    res_rgb = adapter.predict_image(rgb_blocks)

    for label, r in [("white1", res_w1), ("white2", res_w2), ("black", res_b), ("rgb", res_rgb)]:
        assert r.ml_status == "ABSTAIN", f"{label}: {r}"
        assert r.ml_voting is False
        assert r.raw_logits is not None and len(r.raw_logits) == 5
        assert r.softmax_probs is not None and len(r.softmax_probs) == 5
        assert all(math.isfinite(x) for x in r.raw_logits)
        assert math.isclose(sum(r.softmax_probs), 1.0, abs_tol=1e-5)
        assert r.input_stats is not None
        assert r.input_stats["external_rescale_applied"] is False
        assert r.input_stats["shape"] == [1, 250, 250, 3]

    # Input range sanity check
    assert res_w1.input_stats["min"] == 255.0 and res_w1.input_stats["max"] == 255.0
    assert res_b.input_stats["min"] == 0.0 and res_b.input_stats["max"] == 0.0

    # Determinism in inference mode (training=False disables RandomFlip/Rotation/Zoom/Dropout)
    assert np.allclose(res_w1.raw_logits, res_w2.raw_logits, atol=1e-5)
    # Distinct images should not collapse to identical outputs
    assert not np.allclose(res_w1.raw_logits, res_b.raw_logits, atol=1e-3)
