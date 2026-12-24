"""Optional ML inference adapter with strict contract validation.

Key guarantees:
- Zero top-level TensorFlow import so core/baseline/CLI work without TF.
- Lazy loads model at most once per enabled worker instance.
- Never disables Keras safe deserialization or loads arbitrary custom objects.
- Input tensor contract: RGB float32 shape (1, 250, 250, 3), pixel range [0, 255]
  (NO external / 255.0 because final_model.h5 contains internal Rescaling(1/255)).
- Output contract: raw logits shape (1, 5); numerically stable softmax is computed
  over the ENTIRE 5-element vector (never sliced to [:2], never double-softmaxed).
- Unexplained dominant indices ({2, 3, 4}) or ties yield ABSTAIN.
- Default mode is observation-only (non-voting): never raises or lowers content alerts.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from .calibration import SplitConformalClassifier, apply_temperature_scaling
from .config import MLConfig

EXPECTED_H5_MAGIC = b"\x89HDF\r\n\x1a\n"
KNOWN_UNVERIFIED_SHA256 = (
    "86e87fd7410be63089f6c56719daf4ab4ab319e19da59e91d815f8337c9d865c"
)
# Explicit allowlist of harmless built-in Keras layer classes permitted in legacy HDF5
# models BEFORE invoking TensorFlow/tf_keras. Note: tf_keras.models.load_model(...,
# safe_mode=True) applies ONLY to Keras v3 (.keras) archives and does NOT block
# arbitrary Lambda deserialization inside legacy HDF5 (.h5) files.
ALLOWED_H5_LAYER_CLASSES = frozenset(
    {
        "Sequential",
        "InputLayer",
        "RandomFlip",
        "RandomRotation",
        "RandomZoom",
        "Rescaling",
        "Conv2D",
        "MaxPooling2D",
        "Dropout",
        "Flatten",
        "Dense",
    }
)


class MLStartupError(RuntimeError):
    """Raised when require_ml=True and ML prerequisites are unavailable."""


@runtime_checkable
class ModelBackend(Protocol):
    """Pluggable ML inference backend protocol (Keras HDF5, ONNX Runtime, or custom)."""

    name: str

    def validate_model_file(self, model_path: str | Path) -> tuple[bool, str, str | None]: ...

    def load(self, model_path: str) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]: ...


@dataclass(frozen=True)
class MLResult:
    ml_status: str  # DISABLED | UNAVAILABLE | OBSERVED | ABSTAIN | ERROR
    reason_codes: list[str] = field(default_factory=list)
    ml_voting: bool = False
    raw_logits: list[float] | None = None
    softmax_probs: list[float] | None = None
    argmax_index: int | None = None
    predicted_label_hint: str | None = None
    detail: str | None = None
    input_stats: dict[str, Any] | None = None
    temperature: float | None = None
    conformal_set: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ml_status": self.ml_status,
            "reason_codes": list(self.reason_codes),
            "ml_voting": self.ml_voting,
            "raw_logits": self.raw_logits,
            "softmax_probs": self.softmax_probs,
            "argmax_index": self.argmax_index,
            "predicted_label_hint": self.predicted_label_hint,
            "detail": self.detail,
            "input_stats": self.input_stats,
            "temperature": self.temperature,
            "conformal_set": self.conformal_set,
        }


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_h5_header(path: str | Path) -> tuple[bool, str]:
    p = Path(path)
    if not p.exists():
        return False, "ML_MODEL_FILE_MISSING"
    if not p.is_file():
        return False, "ML_MODEL_NOT_A_FILE"
    with open(p, "rb") as f:
        magic = f.read(8)
    if magic.startswith(b"version "):
        return False, "ML_MODEL_IS_LFS_POINTER"
    if magic != EXPECTED_H5_MAGIC:
        return False, "ML_MODEL_INVALID_HDF5_MAGIC"
    return True, "OK"


def preprocess_image_for_model(
    image_path_or_img: str | Path | Image.Image,
    *,
    width: int = 250,
    height: int = 250,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Produce RGB float32 tensor of shape (1, height, width, 3) in range [0, 255].

    Does NOT divide by 255.0 because final_model.h5 contains Rescaling(1/255).
    """
    if isinstance(image_path_or_img, Image.Image):
        img = image_path_or_img.convert("RGB")
    else:
        with Image.open(image_path_or_img) as opened:
            img = opened.convert("RGB")

    resized = img.resize((width, height), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    if arr.shape != (height, width, 3):
        raise ValueError(f"Unexpected preprocessed shape: {arr.shape}")
    tensor = np.expand_dims(arr, axis=0)
    stats = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(np.min(tensor)),
        "max": float(np.max(tensor)),
        "channel_means_rgb": [round(float(np.mean(tensor[0, :, :, c])), 4) for c in range(3)],
        "resampling": "BILINEAR",
        "external_rescale_applied": False,
    }
    return tensor, stats


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def evaluate_raw_logits(
    raw_output: Any,
    config: MLConfig,
    *,
    input_stats: dict[str, Any] | None = None,
) -> MLResult:
    """Validate raw model logits and return an observation-only MLResult.

    Strictly operates over the full output vector (no [:2] slicing).
    """
    try:
        arr = np.asarray(raw_output, dtype=np.float64)
    except Exception as exc:
        return MLResult(
            ml_status="ERROR",
            reason_codes=["ML_INVALID_OUTPUT"],
            detail=f"Cannot convert model output to array: {exc}",
            input_stats=input_stats,
        )

    if arr.ndim == 1:
        arr = np.expand_dims(arr, axis=0)
    if arr.shape != (1, config.expected_num_outputs):
        return MLResult(
            ml_status="ERROR",
            reason_codes=["ML_OUTPUT_SHAPE_MISMATCH"],
            detail=(
                f"Expected shape (1, {config.expected_num_outputs}), got {arr.shape}"
            ),
            input_stats=input_stats,
        )

    vec = arr[0]
    if not np.all(np.isfinite(vec)):
        return MLResult(
            ml_status="ERROR",
            reason_codes=["ML_NON_FINITE_LOGITS"],
            detail="Model output contains NaN or Inf values",
            input_stats=input_stats,
        )

    temp_used = float(getattr(config, "temperature", 1.0))
    if not math.isclose(temp_used, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        probs = apply_temperature_scaling(vec, temp_used)
    else:
        probs = stable_softmax(vec)
    if not np.all(np.isfinite(probs)) or not math.isclose(
        float(np.sum(probs)), 1.0, rel_tol=1e-5, abs_tol=1e-5
    ):
        return MLResult(
            ml_status="ERROR",
            reason_codes=["ML_SOFTMAX_INVALID"],
            detail="Softmax output is invalid",
            input_stats=input_stats,
        )

    raw_list = [float(x) for x in vec.tolist()]
    prob_list = [float(x) for x in probs.tolist()]

    max_val = float(np.max(vec))
    tied_indices = [i for i, x in enumerate(vec) if math.isclose(float(x), max_val, abs_tol=1e-12)]
    argmax_idx = int(tied_indices[0])

    reasons: list[str] = ["ML_OBSERVATION_ONLY_UNVERIFIED_LABELS"]
    if len(tied_indices) > 1:
        return MLResult(
            ml_status="ABSTAIN",
            reason_codes=["ML_TIE", *reasons],
            ml_voting=False,
            raw_logits=raw_list,
            softmax_probs=prob_list,
            argmax_index=None,
            predicted_label_hint=None,
            detail=f"Top logits tied across indices {tied_indices}",
            input_stats=input_stats,
            temperature=temp_used,
        )

    conformal_set: list[int] | None = None
    conformal_reason: str | None = None
    conformal_qhat = getattr(config, "conformal_qhat", None)
    if conformal_qhat is not None:
        conformal = SplitConformalClassifier(
            alpha=float(getattr(config, "conformal_alpha", 0.05)),
            qhat=float(conformal_qhat),
        )
        conformal_set, conf_abstain, conformal_reason = conformal.classify_with_abstention(probs)
        if conf_abstain and conformal_reason is not None:
            hint_for_abstain = config.class_labels.get(argmax_idx)
            return MLResult(
                ml_status="ABSTAIN",
                reason_codes=[conformal_reason, *reasons],
                ml_voting=False,
                raw_logits=raw_list,
                softmax_probs=prob_list,
                argmax_index=argmax_idx,
                predicted_label_hint=hint_for_abstain,
                detail=(
                    f"Conformal prediction set {conformal_set} triggered abstention "
                    f"({conformal_reason}, qhat={conformal_qhat})"
                ),
                input_stats=input_stats,
                temperature=temp_used,
                conformal_set=conformal_set,
            )

    if argmax_idx not in config.class_labels:
        return MLResult(
            ml_status="ABSTAIN",
            reason_codes=["ML_UNEXPLAINED_CLASS_DOMINANT", *reasons],
            ml_voting=False,
            raw_logits=raw_list,
            softmax_probs=prob_list,
            argmax_index=argmax_idx,
            predicted_label_hint=f"unexplained_class_{argmax_idx}",
            detail=(
                f"Dominant output index {argmax_idx} has no verified label; "
                "full-vector softmax preserved without slicing"
            ),
            input_stats=input_stats,
            temperature=temp_used,
            conformal_set=conformal_set,
        )

    hint = config.class_labels[argmax_idx]
    if not config.labels_verified:
        return MLResult(
            ml_status="ABSTAIN",
            reason_codes=["ML_LABELS_UNVERIFIED", *reasons],
            ml_voting=False,
            raw_logits=raw_list,
            softmax_probs=prob_list,
            argmax_index=argmax_idx,
            predicted_label_hint=hint,
            detail=(
                f"Observed uncalibrated logit argmax={argmax_idx} ('{hint}'), "
                "abstaining from voting until labels and calibration are verified"
            ),
            input_stats=input_stats,
            temperature=temp_used,
            conformal_set=conformal_set,
        )

    return MLResult(
        ml_status="OBSERVED",
        reason_codes=reasons,
        ml_voting=False,
        raw_logits=raw_list,
        softmax_probs=prob_list,
        argmax_index=argmax_idx,
        predicted_label_hint=hint,
        detail="Observed in non-voting mode",
        input_stats=input_stats,
        temperature=temp_used,
        conformal_set=conformal_set,
    )


def verify_h5_layer_allowlist(path: str | Path) -> tuple[bool, str, str | None]:
    """Inspect legacy HDF5 model_config via h5py BEFORE invoking TensorFlow.

    Rejects any non-allowlisted layer class (such as Lambda) because tf_keras ignores
    safe_mode=True for legacy .h5 format files.
    """
    import json

    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError:
        return False, "ML_H5PY_MISSING", "h5py is required to inspect HDF5 model_config before load"

    def _walk_layers(node: Any, found: list[str]) -> None:
        if isinstance(node, dict):
            cls_name = node.get("class_name")
            if isinstance(cls_name, str):
                found.append(cls_name)
            cfg = node.get("config")
            if isinstance(cfg, dict) and isinstance(cfg.get("layers"), list):
                for sub in cfg["layers"]:
                    _walk_layers(sub, found)

    try:
        with h5py.File(str(path), "r") as hf:
            raw = hf.attrs.get("model_config")
            if raw is None:
                return False, "ML_MODEL_CONFIG_MISSING", "HDF5 missing model_config attribute"
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            if len(text) > 256_000:
                return False, "ML_MODEL_CONFIG_TOO_LARGE", "HDF5 model_config exceeds safety bound"
            mc = json.loads(text)
    except Exception as exc:
        return False, "ML_MODEL_CONFIG_INVALID", f"Failed to read HDF5 model_config: {exc}"

    classes: list[str] = []
    _walk_layers(mc, classes)
    if not classes:
        return False, "ML_MODEL_CONFIG_INVALID", "No layer classes found in model_config"
    disallowed = sorted({c for c in classes if c not in ALLOWED_H5_LAYER_CLASSES})
    if disallowed:
        return (
            False,
            "ML_UNSAFE_LAYER_CLASS",
            f"Disallowed layer class(es) in legacy HDF5 model_config: {disallowed}",
        )
    return True, "OK", None


def _default_tf_loader(model_path: str) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    """Load a verified Keras HDF5 model using TensorFlow/tf_keras in inference mode.

    WARNING: In tf_keras 2.22.0, `safe_mode=True` ONLY applies to `.keras` v3 zip archives
    and is silently ignored for legacy `.h5` files (see tf_keras/src/saving/saving_api.py).
    Therefore MLAdapter enforces `verify_h5_layer_allowlist()` via h5py BEFORE calling
    this loader, and callers must only load trusted, hash-verified HDF5 artifacts.
    """
    import tensorflow as tf  # type: ignore[import-not-found]

    keras_mod = getattr(tf, "keras", None)
    loader_source = "tf.keras"
    try:
        import tf_keras  # type: ignore[import-not-found]

        keras_mod = tf_keras
        loader_source = "tf_keras"
    except ImportError:
        pass

    if keras_mod is None:
        raise RuntimeError("No compatible Keras loader available in TensorFlow environment")

    model = keras_mod.models.load_model(model_path, compile=False, safe_mode=True)

    def predict_fn(tensor: np.ndarray) -> np.ndarray:
        out = model(tensor, training=False)
        return out.numpy() if hasattr(out, "numpy") else np.asarray(out)

    meta = {
        "tensorflow_version": getattr(tf, "__version__", "unknown"),
        "loader": loader_source,
        "keras_version": getattr(keras_mod, "__version__", "unknown"),
        "safe_mode_effective_for_h5": False,
        "h5_layer_allowlist_checked": True,
        "input_shape": [None if d is None else int(d) for d in model.input_shape],
        "output_shape": [None if d is None else int(d) for d in model.output_shape],
        "total_params": int(model.count_params()),
    }
    return predict_fn, meta


class KerasH5Backend:
    """Default legacy Keras HDF5 backend with strict pre-load layer allowlist checks."""

    name = "keras_h5"

    def validate_model_file(self, model_path: str | Path) -> tuple[bool, str, str | None]:
        ok, hdr_reason = verify_h5_header(model_path)
        if not ok:
            return False, hdr_reason, f"Model file check failed: {model_path}"
        return verify_h5_layer_allowlist(model_path)

    def load(self, model_path: str) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        return _default_tf_loader(model_path)


class ONNXModelBackend:
    """Optional lazy-loading ONNX Runtime backend (requires extra: pip install .[onnx])."""

    name = "onnx"

    def validate_model_file(self, model_path: str | Path) -> tuple[bool, str, str | None]:
        p = Path(model_path)
        if not p.exists():
            return False, "ML_MODEL_FILE_MISSING", f"ONNX model file missing: {p}"
        if not p.is_file():
            return False, "ML_MODEL_NOT_A_FILE", f"ONNX model path is not a file: {p}"
        return True, "OK", None

    def load(self, model_path: str) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        import onnxruntime as ort  # type: ignore[import-not-found]

        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape
        output_shape = session.get_outputs()[0].shape

        def predict_fn(tensor: np.ndarray) -> np.ndarray:
            out = session.run(None, {input_name: tensor.astype(np.float32)})
            return np.asarray(out[0])

        meta = {
            "loader": "onnxruntime",
            "onnxruntime_version": getattr(ort, "__version__", "unknown"),
            "input_name": input_name,
            "input_shape": [None if not isinstance(d, int) else d for d in input_shape],
            "output_shape": [None if not isinstance(d, int) else d for d in output_shape],
            "providers": session.get_providers(),
        }
        return predict_fn, meta


class MLAdapter:
    """Lazy-loading, observation-only ML inference adapter."""

    def __init__(
        self,
        config: MLConfig,
        *,
        loader_fn: Callable[[str], tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]] | None = None,
        backend: ModelBackend | None = None,
    ) -> None:
        self.config = config
        if backend is not None:
            self._backend: ModelBackend = backend
        elif getattr(config, "backend", "keras_h5") == "onnx":
            self._backend = ONNXModelBackend()
        else:
            self._backend = KerasH5Backend()
        self._loader_fn = loader_fn
        self._predict_fn: Callable[[np.ndarray], np.ndarray] | None = None
        self._load_error_code: str | None = None
        self._load_error_detail: str | None = None
        self._loaded = False
        self.model_meta: dict[str, Any] = {}

    def check_availability(self) -> MLResult:
        """Check whether ML is disabled, available, or unavailable without leaking exceptions."""
        if not self.config.enabled:
            return MLResult(
                ml_status="DISABLED",
                reason_codes=["ML_DISABLED_BY_CONFIG"],
                detail="ML inference is disabled in configuration",
            )

        self._ensure_loaded()
        if self._load_error_code is not None:
            return MLResult(
                ml_status="UNAVAILABLE",
                reason_codes=[self._load_error_code],
                detail=self._load_error_detail,
            )

        return MLResult(
            ml_status="OBSERVED",
            reason_codes=["ML_READY_OBSERVE_ONLY"],
            detail=f"Model loaded ({self.model_meta.get('loader', 'custom')})",
        )

    def assert_startup_ready(self) -> None:
        """Fail explicitly if require_ml=True and ML cannot be loaded."""
        if not self.config.require_ml:
            return
        if not self.config.enabled:
            raise MLStartupError("require_ml=True but ml.enabled=False")
        status = self.check_availability()
        if status.ml_status == "UNAVAILABLE":
            raise MLStartupError(
                f"ML required at startup but unavailable ({status.reason_codes}): {status.detail}"
            )

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        if not self.config.model_path:
            self._load_error_code = "ML_MODEL_PATH_MISSING"
            self._load_error_detail = "ml.model_path is not configured"
            return

        if self._loader_fn is not None:
            # Custom loader_fn path (used by tests & custom harnesses): keep HDF5 header check.
            ok, hdr_reason = verify_h5_header(self.config.model_path)
            if not ok:
                self._load_error_code = hdr_reason
                self._load_error_detail = f"Model file check failed: {self.config.model_path}"
                return
        elif isinstance(self._backend, KerasH5Backend):
            ok, hdr_reason = verify_h5_header(self.config.model_path)
            if not ok:
                self._load_error_code = hdr_reason
                self._load_error_detail = f"Model file check failed: {self.config.model_path}"
                return
        else:
            ok, b_code, b_detail = self._backend.validate_model_file(self.config.model_path)
            if not ok:
                self._load_error_code = b_code
                self._load_error_detail = b_detail
                return

        if self.config.expected_sha256:
            actual = compute_file_sha256(self.config.model_path)
            if actual != self.config.expected_sha256.lower():
                self._load_error_code = "ML_MODEL_SHA256_MISMATCH"
                self._load_error_detail = (
                    f"Expected SHA-256 {self.config.expected_sha256.lower()}, got {actual}"
                )
                return

        if self._loader_fn is None and isinstance(self._backend, KerasH5Backend):
            safe_ok, safe_code, safe_detail = verify_h5_layer_allowlist(self.config.model_path)
            if not safe_ok:
                self._load_error_code = safe_code
                self._load_error_detail = safe_detail
                return

        try:
            if self._loader_fn is not None:
                self._predict_fn, self.model_meta = self._loader_fn(self.config.model_path)
            else:
                self._predict_fn, self.model_meta = self._backend.load(self.config.model_path)
        except ImportError as exc:
            self._load_error_code = "ML_DEPENDENCY_MISSING"
            self._load_error_detail = f"ML runtime dependency not installed for backend '{self._backend.name}': {exc}"
        except Exception as exc:
            self._load_error_code = "ML_MODEL_LOAD_FAILED"
            self._load_error_detail = f"Failed to load model safely: {exc}"

    def predict_image(self, image_path_or_img: str | Path | Image.Image) -> MLResult:
        """Run observation-only inference on an image."""
        if not self.config.enabled:
            return MLResult(
                ml_status="DISABLED",
                reason_codes=["ML_DISABLED_BY_CONFIG"],
                detail="ML inference is disabled by configuration",
            )

        self._ensure_loaded()
        if self._load_error_code is not None or self._predict_fn is None:
            return MLResult(
                ml_status="UNAVAILABLE",
                reason_codes=[self._load_error_code or "ML_MODEL_LOAD_FAILED"],
                detail=self._load_error_detail,
            )

        try:
            tensor, stats = preprocess_image_for_model(
                image_path_or_img,
                width=self.config.input_width,
                height=self.config.input_height,
            )
            raw_output = self._predict_fn(tensor)
        except Exception as exc:
            return MLResult(
                ml_status="ERROR",
                reason_codes=["ML_INFERENCE_FAILED"],
                detail=f"Inference failed: {exc}",
            )

        return evaluate_raw_logits(raw_output, self.config, input_stats=stats)
