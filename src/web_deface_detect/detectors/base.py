"""Plugin protocol, finding dataclass, and registry for extensible signal detectors."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

VALID_SEVERITIES = frozenset({"LOW", "MEDIUM", "HIGH"})
ENTRY_POINT_GROUP = "web_deface_detect.detectors"


@dataclass(frozen=True)
class SignalFinding:
    """Normalized finding emitted by any built-in or third-party signal detector."""

    detector: str
    reason_code: str
    severity: str = "MEDIUM"  # LOW | MEDIUM | HIGH
    score: float | None = None
    detail: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sev = self.severity.upper()
        if sev not in VALID_SEVERITIES:
            raise ValueError(f"Invalid SignalFinding severity: {self.severity!r}")
        if sev != self.severity:
            object.__setattr__(self, "severity", sev)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "reason_code": self.reason_code,
            "severity": self.severity,
            "score": round(self.score, 6) if self.score is not None else None,
            "detail": self.detail,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DetectorContext:
    """Read-only comparison context passed to registered signal detectors."""

    baseline_snapshot: Any
    current_snapshot: Any
    baseline_viewport_rgb: np.ndarray | None = None
    current_viewport_rgb: np.ndarray | None = None
    viewport_mask: np.ndarray | None = None


@runtime_checkable
class SignalDetector(Protocol):
    """Protocol implemented by pluggable website defacement/change detectors."""

    name: str

    def detect(self, ctx: DetectorContext) -> list[SignalFinding]: ...


class DetectorRegistry:
    """Registry managing built-in and entry-point-discovered SignalDetector plugins."""

    def __init__(self) -> None:
        self._detectors: dict[str, SignalDetector] = {}

    def register(self, detector: SignalDetector, *, replace: bool = False) -> None:
        name = getattr(detector, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("SignalDetector must define a non-empty string 'name'")
        if not callable(getattr(detector, "detect", None)):
            raise ValueError(f"Detector '{name}' must implement a callable detect(ctx)")
        if name in self._detectors and not replace:
            raise ValueError(f"Detector '{name}' is already registered")
        self._detectors[name] = detector

    def unregister(self, name: str) -> bool:
        return self._detectors.pop(name, None) is not None

    def get(self, name: str) -> SignalDetector | None:
        return self._detectors.get(name)

    def list_detectors(self) -> list[str]:
        return sorted(self._detectors.keys())

    def discover_entry_points(
        self,
        group: str = ENTRY_POINT_GROUP,
        *,
        replace: bool = False,
    ) -> list[str]:
        """Load detector plugins exposed via Python package entry points."""
        loaded: list[str] = []
        eps = entry_points(group=group)
        for ep in eps:
            try:
                obj = ep.load()
                detector = obj() if isinstance(obj, type) or (
                    callable(obj) and not hasattr(obj, "detect")
                ) else obj
                name = getattr(detector, "name", ep.name)
                if name in self._detectors and not replace:
                    continue
                self.register(detector, replace=replace)
                loaded.append(name)
            except Exception as exc:
                logger.warning("Failed to load detector entry point '%s': %s", ep.name, exc)
        return loaded

    def run_all(self, ctx: DetectorContext) -> list[SignalFinding]:
        """Execute all registered detectors safely without allowing one plugin to abort a scan."""
        findings: list[SignalFinding] = []
        for name in sorted(self._detectors.keys()):
            det = self._detectors[name]
            try:
                emitted = det.detect(ctx)
                if emitted:
                    findings.extend(emitted)
            except Exception as exc:
                logger.warning("Detector plugin '%s' raised %s: %s", name, type(exc).__name__, exc)
                findings.append(
                    SignalFinding(
                        detector=name,
                        reason_code="PLUGIN_DETECTOR_ERROR",
                        severity="LOW",
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )
        return findings
