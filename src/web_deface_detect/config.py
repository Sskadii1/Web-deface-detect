"""Configuration schema, validation, and render profile hashing."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import RULES_VERSION
from .network_policy import validate_url_syntax

MAX_ALLOWED_MASK_AREA_RATIO = 0.25


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid."""


@dataclass(frozen=True)
class RenderConfig:
    viewport_width: int = 1280
    viewport_height: int = 720
    locale: str = "en-US"
    timezone_id: str = "UTC"
    device_scale_factor: float = 1.0
    color_scheme: str = "light"
    timeout_ms: int = 30000
    settle_ms: int = 500
    max_full_page_height: int = 4000
    max_pixels: int = 12_000_000
    max_image_bytes: int = 8 * 1024 * 1024
    user_agent: str | None = None

    def profile_dict(self) -> dict[str, Any]:
        return {
            "viewport_width": self.viewport_width,
            "viewport_height": self.viewport_height,
            "locale": self.locale,
            "timezone_id": self.timezone_id,
            "device_scale_factor": self.device_scale_factor,
            "color_scheme": self.color_scheme,
            "max_full_page_height": self.max_full_page_height,
            "max_pixels": self.max_pixels,
            "user_agent": self.user_agent,
        }

    def profile_hash(self) -> str:
        payload = json.dumps(self.profile_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PolicyConfig:
    block_private_ips: bool = True
    allow_subresource_hosts: tuple[str, ...] = ()
    allow_iframe_hosts: tuple[str, ...] = ()
    max_redirects: int = 5
    max_requests_per_scan: int = 200
    max_mask_area_ratio: float = MAX_ALLOWED_MASK_AREA_RATIO
    chromium_sandbox: bool = True
    ignore_https_errors: bool = False


@dataclass(frozen=True)
class ThresholdsConfig:
    """Experimental default thresholds (uncalibrated on real-world SOC corpus)."""

    rules_version: str = RULES_VERSION
    ssim_unchanged_min: float = 0.985
    ssim_major_change_max: float = 0.72
    ssim_below_fold_review_max: float = 0.95
    phash_unchanged_max: int = 4
    phash_major_change_min: int = 14
    changed_pixel_unchanged_max: float = 0.015
    changed_pixel_major_min: float = 0.25
    text_similarity_unchanged_min: float = 0.97
    text_similarity_major_max: float = 0.50
    dom_similarity_unchanged_min: float = 0.95
    dom_similarity_major_max: float = 0.55
    recovery_consecutive_clean: int = 2
    recapture_confirm: bool = True
    note: str = "EXPERIMENTAL_UNVERIFIED_DEFAULTS"


@dataclass(frozen=True)
class MLConfig:
    enabled: bool = False
    mode: str = "observe"  # "observe" (default, non-voting)
    require_ml: bool = False
    backend: str = "keras_h5"  # "keras_h5" | "onnx"
    model_path: str | None = None
    expected_sha256: str | None = None
    input_height: int = 250
    input_width: int = 250
    expected_num_outputs: int = 5
    class_labels: dict[int, str] = field(
        default_factory=lambda: {0: "clean", 1: "defaced"}
    )
    labels_verified: bool = False
    temperature: float = 1.0
    conformal_alpha: float = 0.05
    conformal_qhat: float | None = None


@dataclass(frozen=True)
class StorageConfig:
    data_dir: str = "data"
    db_path: str = "data/monitor.db"
    evidence_dir: str = "data/evidence"
    events_jsonl_path: str = "data/events.jsonl"
    retention_days: int = 30
    max_storage_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GiB
    max_jsonl_bytes: int = 50 * 1024 * 1024  # 50 MiB rotation limit
    max_db_bytes: int = 512 * 1024 * 1024  # 512 MiB warning threshold
    retention_interval_sec: int = 3600


@dataclass(frozen=True)
class WebhookConfig:
    enabled: bool = False
    url: str | None = None
    secret_env: str = "WEB_DEFACE_WEBHOOK_SECRET"
    timeout_sec: float = 5.0
    max_retries: int = 3
    backoff_base_sec: float = 0.5
    verify_tls: bool = True


@dataclass(frozen=True)
class AlertsConfig:
    console_enabled: bool = True
    jsonl_enabled: bool = True
    webhook: WebhookConfig = field(default_factory=WebhookConfig)


@dataclass(frozen=True)
class SchedulerConfig:
    max_concurrency: int = 2
    default_interval_sec: int = 300
    max_retries: int = 2
    backoff_base_sec: float = 1.0
    jitter_ratio: float = 0.2


@dataclass(frozen=True)
class TargetConfig:
    id: str
    url: str
    interval_sec: int = 300
    enabled: bool = True
    allowed_hosts: tuple[str, ...] = ()
    ignore_selectors: tuple[str, ...] = ()
    ready_selector: str | None = None
    trusted_external_domains: tuple[str, ...] = ()
    important_link_patterns: tuple[str, ...] = ()
    max_mask_area_ratio: float = MAX_ALLOWED_MASK_AREA_RATIO


@dataclass(frozen=True)
class AppConfig:
    targets: tuple[TargetConfig, ...]
    render: RenderConfig = field(default_factory=RenderConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize config without secrets."""
        return asdict(self)


def _check_positive_int(val: Any, name: str, minimum: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}")
    return val


def _check_ratio(val: Any, name: str, low: float = 0.0, high: float = 1.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigError(f"{name} must be a number between {low} and {high}")
    f = float(val)
    if not (low <= f <= high):
        raise ConfigError(f"{name} must be between {low} and {high}")
    return f


def load_config(path: str | Path) -> AppConfig:
    """Load and strictly validate a YAML configuration file.

    Never connects to any network endpoint.
    """
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigError(f"Configuration file not found: {cfg_path}")
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration path is not a file: {cfg_path}")

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(f"Failed to parse YAML config {cfg_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a YAML mapping")

    return parse_config_dict(raw, base_dir=cfg_path.parent)


def parse_config_dict(raw: dict[str, Any], base_dir: Path | None = None) -> AppConfig:
    """Parse and validate a config dictionary."""
    base = base_dir or Path.cwd()

    render_raw = raw.get("render") or {}
    if not isinstance(render_raw, dict):
        raise ConfigError("render must be a mapping")
    color_scheme = str(render_raw.get("color_scheme", "light"))
    if color_scheme not in {"light", "dark", "no-preference"}:
        raise ConfigError(f"Invalid render.color_scheme: {color_scheme}")
    render = RenderConfig(
        viewport_width=_check_positive_int(
            render_raw.get("viewport_width", 1280), "render.viewport_width", 320
        ),
        viewport_height=_check_positive_int(
            render_raw.get("viewport_height", 720), "render.viewport_height", 240
        ),
        locale=str(render_raw.get("locale", "en-US")),
        timezone_id=str(render_raw.get("timezone_id", "UTC")),
        device_scale_factor=float(render_raw.get("device_scale_factor", 1.0)),
        color_scheme=color_scheme,
        timeout_ms=_check_positive_int(
            render_raw.get("timeout_ms", 30000), "render.timeout_ms", 1000
        ),
        settle_ms=_check_positive_int(
            render_raw.get("settle_ms", 500), "render.settle_ms", 0
        ),
        max_full_page_height=_check_positive_int(
            render_raw.get("max_full_page_height", 4000),
            "render.max_full_page_height",
            240,
        ),
        max_pixels=_check_positive_int(
            render_raw.get("max_pixels", 12_000_000), "render.max_pixels", 100_000
        ),
        max_image_bytes=_check_positive_int(
            render_raw.get("max_image_bytes", 8 * 1024 * 1024),
            "render.max_image_bytes",
            1024,
        ),
        user_agent=render_raw.get("user_agent"),
    )

    policy_raw = raw.get("policy") or {}
    if not isinstance(policy_raw, dict):
        raise ConfigError("policy must be a mapping")
    chromium_sandbox = bool(policy_raw.get("chromium_sandbox", True))
    if not chromium_sandbox:
        raise ConfigError(
            "policy.chromium_sandbox must remain true; refusing to disable sandbox"
        )
    ignore_https_errors = bool(policy_raw.get("ignore_https_errors", False))
    if ignore_https_errors:
        raise ConfigError(
            "policy.ignore_https_errors must remain false; refusing to disable TLS verification"
        )
    policy_max_mask = _check_ratio(
        policy_raw.get("max_mask_area_ratio", MAX_ALLOWED_MASK_AREA_RATIO),
        "policy.max_mask_area_ratio",
        0.0,
        0.5,
    )
    policy = PolicyConfig(
        block_private_ips=bool(policy_raw.get("block_private_ips", True)),
        allow_subresource_hosts=tuple(
            str(h).lower() for h in (policy_raw.get("allow_subresource_hosts") or ())
        ),
        allow_iframe_hosts=tuple(
            str(h).lower() for h in (policy_raw.get("allow_iframe_hosts") or ())
        ),
        max_redirects=_check_positive_int(
            policy_raw.get("max_redirects", 5), "policy.max_redirects", 0
        ),
        max_requests_per_scan=_check_positive_int(
            policy_raw.get("max_requests_per_scan", 200),
            "policy.max_requests_per_scan",
            1,
        ),
        max_mask_area_ratio=policy_max_mask,
        chromium_sandbox=chromium_sandbox,
        ignore_https_errors=ignore_https_errors,
    )

    th_raw = raw.get("thresholds") or {}
    if not isinstance(th_raw, dict):
        raise ConfigError("thresholds must be a mapping")
    thresholds = ThresholdsConfig(
        rules_version=str(th_raw.get("rules_version", RULES_VERSION)),
        ssim_unchanged_min=_check_ratio(
            th_raw.get("ssim_unchanged_min", 0.985), "thresholds.ssim_unchanged_min"
        ),
        ssim_major_change_max=_check_ratio(
            th_raw.get("ssim_major_change_max", 0.72), "thresholds.ssim_major_change_max"
        ),
        ssim_below_fold_review_max=_check_ratio(
            th_raw.get("ssim_below_fold_review_max", 0.95),
            "thresholds.ssim_below_fold_review_max",
        ),
        phash_unchanged_max=_check_positive_int(
            th_raw.get("phash_unchanged_max", 4), "thresholds.phash_unchanged_max", 0
        ),
        phash_major_change_min=_check_positive_int(
            th_raw.get("phash_major_change_min", 14),
            "thresholds.phash_major_change_min",
            1,
        ),
        changed_pixel_unchanged_max=_check_ratio(
            th_raw.get("changed_pixel_unchanged_max", 0.015),
            "thresholds.changed_pixel_unchanged_max",
        ),
        changed_pixel_major_min=_check_ratio(
            th_raw.get("changed_pixel_major_min", 0.25),
            "thresholds.changed_pixel_major_min",
        ),
        text_similarity_unchanged_min=_check_ratio(
            th_raw.get("text_similarity_unchanged_min", 0.97),
            "thresholds.text_similarity_unchanged_min",
        ),
        text_similarity_major_max=_check_ratio(
            th_raw.get("text_similarity_major_max", 0.50),
            "thresholds.text_similarity_major_max",
        ),
        dom_similarity_unchanged_min=_check_ratio(
            th_raw.get("dom_similarity_unchanged_min", 0.95),
            "thresholds.dom_similarity_unchanged_min",
        ),
        dom_similarity_major_max=_check_ratio(
            th_raw.get("dom_similarity_major_max", 0.55),
            "thresholds.dom_similarity_major_max",
        ),
        recovery_consecutive_clean=_check_positive_int(
            th_raw.get("recovery_consecutive_clean", 2),
            "thresholds.recovery_consecutive_clean",
            1,
        ),
        recapture_confirm=bool(th_raw.get("recapture_confirm", True)),
        note=str(th_raw.get("note", "EXPERIMENTAL_UNVERIFIED_DEFAULTS")),
    )

    ml_raw = raw.get("ml") or {}
    if not isinstance(ml_raw, dict):
        raise ConfigError("ml must be a mapping")
    ml_mode = str(ml_raw.get("mode", "observe"))
    if ml_mode != "observe":
        raise ConfigError(
            f"Unsupported ml.mode '{ml_mode}': only 'observe' is allowed until labels are verified and calibrated"
        )
    model_path = ml_raw.get("model_path")
    if model_path is not None:
        mp = Path(str(model_path))
        if not mp.is_absolute():
            model_path = str((base / mp).resolve())
        else:
            model_path = str(mp)
    ml_backend = str(ml_raw.get("backend", "keras_h5")).strip().lower()
    if ml_backend not in {"keras_h5", "onnx"}:
        raise ConfigError(
            f"Unsupported ml.backend '{ml_backend}': expected 'keras_h5' or 'onnx'"
        )
    ml_temp_raw = ml_raw.get("temperature", 1.0)
    if isinstance(ml_temp_raw, bool) or not isinstance(ml_temp_raw, (int, float)) or float(ml_temp_raw) <= 0.0:
        raise ConfigError("ml.temperature must be a positive number")
    ml_temp = float(ml_temp_raw)
    ml_alpha = _check_ratio(ml_raw.get("conformal_alpha", 0.05), "ml.conformal_alpha", 1e-6, 0.999999)
    ml_qhat_raw = ml_raw.get("conformal_qhat")
    ml_qhat = (
        _check_ratio(ml_qhat_raw, "ml.conformal_qhat", 0.0, 1.0)
        if ml_qhat_raw is not None
        else None
    )
    ml_labels_raw = ml_raw.get("class_labels") or {0: "clean", 1: "defaced"}
    ml_labels = {int(k): str(v) for k, v in ml_labels_raw.items()}
    ml = MLConfig(
        enabled=bool(ml_raw.get("enabled", False)),
        mode=ml_mode,
        require_ml=bool(ml_raw.get("require_ml", False)),
        backend=ml_backend,
        model_path=model_path,
        expected_sha256=(
            str(ml_raw["expected_sha256"]).lower()
            if ml_raw.get("expected_sha256")
            else None
        ),
        input_height=_check_positive_int(
            ml_raw.get("input_height", 250), "ml.input_height", 16
        ),
        input_width=_check_positive_int(
            ml_raw.get("input_width", 250), "ml.input_width", 16
        ),
        expected_num_outputs=_check_positive_int(
            ml_raw.get("expected_num_outputs", 5), "ml.expected_num_outputs", 2
        ),
        class_labels=ml_labels,
        labels_verified=bool(ml_raw.get("labels_verified", False)),
        temperature=ml_temp,
        conformal_alpha=ml_alpha,
        conformal_qhat=ml_qhat,
    )

    st_raw = raw.get("storage") or {}
    if not isinstance(st_raw, dict):
        raise ConfigError("storage must be a mapping")

    def _resolve_path(val: str) -> str:
        p = Path(val)
        return str(p if p.is_absolute() else (base / p).resolve())

    env_data_dir = os.environ.get("WEB_DEFACE_DATA_DIR", "").strip()
    if env_data_dir:
        data_dir = str(Path(env_data_dir).resolve())
        default_db = os.path.join(data_dir, "monitor.db")
        default_ev = os.path.join(data_dir, "evidence")
        default_jsonl = os.path.join(data_dir, "events.jsonl")
    else:
        data_dir = _resolve_path(str(st_raw.get("data_dir", "data")))
        default_db = os.path.join(data_dir, "monitor.db")
        default_ev = os.path.join(data_dir, "evidence")
        default_jsonl = os.path.join(data_dir, "events.jsonl")
    storage = StorageConfig(
        data_dir=data_dir,
        db_path=_resolve_path(str(st_raw.get("db_path", default_db))),
        evidence_dir=_resolve_path(str(st_raw.get("evidence_dir", default_ev))),
        events_jsonl_path=_resolve_path(str(st_raw.get("events_jsonl_path", default_jsonl))),
        retention_days=_check_positive_int(
            st_raw.get("retention_days", 30), "storage.retention_days", 1
        ),
        max_storage_bytes=_check_positive_int(
            st_raw.get("max_storage_bytes", 2 * 1024 * 1024 * 1024),
            "storage.max_storage_bytes",
            1024 * 1024,
        ),
        max_jsonl_bytes=_check_positive_int(
            st_raw.get("max_jsonl_bytes", 50 * 1024 * 1024),
            "storage.max_jsonl_bytes",
            1024,
        ),
        max_db_bytes=_check_positive_int(
            st_raw.get("max_db_bytes", 512 * 1024 * 1024),
            "storage.max_db_bytes",
            1024 * 1024,
        ),
        retention_interval_sec=_check_positive_int(
            st_raw.get("retention_interval_sec", 3600),
            "storage.retention_interval_sec",
            1,
        ),
    )

    al_raw = raw.get("alerts") or {}
    if not isinstance(al_raw, dict):
        raise ConfigError("alerts must be a mapping")
    wh_raw = al_raw.get("webhook") or {}
    if not isinstance(wh_raw, dict):
        raise ConfigError("alerts.webhook must be a mapping")
    wh_enabled = bool(wh_raw.get("enabled", False))
    wh_url = str(wh_raw["url"]) if wh_raw.get("url") else None
    wh_verify_tls = bool(wh_raw.get("verify_tls", True))
    if wh_enabled:
        if not wh_url:
            raise ConfigError("alerts.webhook.url is required when webhook is enabled")
        parsed_wh = validate_url_syntax(wh_url)
        if parsed_wh.scheme != "https":
            raise ConfigError("alerts.webhook.url must use https://")
        if not wh_verify_tls:
            raise ConfigError("alerts.webhook.verify_tls must remain true")
    alerts = AlertsConfig(
        console_enabled=bool(al_raw.get("console_enabled", True)),
        jsonl_enabled=bool(al_raw.get("jsonl_enabled", True)),
        webhook=WebhookConfig(
            enabled=wh_enabled,
            url=wh_url,
            secret_env=str(wh_raw.get("secret_env", "WEB_DEFACE_WEBHOOK_SECRET")),
            timeout_sec=float(wh_raw.get("timeout_sec", 5.0)),
            max_retries=_check_positive_int(
                wh_raw.get("max_retries", 3), "alerts.webhook.max_retries", 0
            ),
            backoff_base_sec=float(wh_raw.get("backoff_base_sec", 0.5)),
            verify_tls=wh_verify_tls,
        ),
    )

    sch_raw = raw.get("scheduler") or {}
    if not isinstance(sch_raw, dict):
        raise ConfigError("scheduler must be a mapping")
    scheduler = SchedulerConfig(
        max_concurrency=_check_positive_int(
            sch_raw.get("max_concurrency", 2), "scheduler.max_concurrency", 1
        ),
        default_interval_sec=_check_positive_int(
            sch_raw.get("default_interval_sec", 300),
            "scheduler.default_interval_sec",
            1,
        ),
        max_retries=_check_positive_int(
            sch_raw.get("max_retries", 2), "scheduler.max_retries", 0
        ),
        backoff_base_sec=float(sch_raw.get("backoff_base_sec", 1.0)),
        jitter_ratio=_check_ratio(
            sch_raw.get("jitter_ratio", 0.2), "scheduler.jitter_ratio", 0.0, 1.0
        ),
    )

    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list) or not targets_raw:
        raise ConfigError("targets must be a non-empty list")

    seen_ids: set[str] = set()
    targets: list[TargetConfig] = []
    for idx, t in enumerate(targets_raw):
        if not isinstance(t, dict):
            raise ConfigError(f"targets[{idx}] must be a mapping")
        tid = str(t.get("id", "")).strip()
        if not tid or not all(c.isalnum() or c in "-_." for c in tid):
            raise ConfigError(f"targets[{idx}].id is missing or invalid: {tid!r}")
        if tid in seen_ids:
            raise ConfigError(f"Duplicate target id: {tid}")
        seen_ids.add(tid)

        turl = str(t.get("url", "")).strip()
        if not turl:
            raise ConfigError(f"targets[{idx}].url is required")
        validate_url_syntax(turl)

        t_max_mask = _check_ratio(
            t.get("max_mask_area_ratio", policy.max_mask_area_ratio),
            f"targets[{idx}].max_mask_area_ratio",
            0.0,
            0.5,
        )
        if t_max_mask > policy.max_mask_area_ratio:
            raise ConfigError(
                f"targets[{idx}].max_mask_area_ratio ({t_max_mask}) exceeds policy cap ({policy.max_mask_area_ratio})"
            )

        targets.append(
            TargetConfig(
                id=tid,
                url=turl,
                interval_sec=_check_positive_int(
                    t.get("interval_sec", scheduler.default_interval_sec),
                    f"targets[{idx}].interval_sec",
                    1,
                ),
                enabled=bool(t.get("enabled", True)),
                allowed_hosts=tuple(
                    str(h).lower() for h in (t.get("allowed_hosts") or ())
                ),
                ignore_selectors=tuple(str(s) for s in (t.get("ignore_selectors") or ())),
                ready_selector=(
                    str(t["ready_selector"]) if t.get("ready_selector") else None
                ),
                trusted_external_domains=tuple(
                    str(d).lower() for d in (t.get("trusted_external_domains") or ())
                ),
                important_link_patterns=tuple(
                    str(p) for p in (t.get("important_link_patterns") or ())
                ),
                max_mask_area_ratio=t_max_mask,
            )
        )

    return AppConfig(
        targets=tuple(targets),
        render=render,
        policy=policy,
        thresholds=thresholds,
        ml=ml,
        storage=storage,
        alerts=alerts,
        scheduler=scheduler,
    )
