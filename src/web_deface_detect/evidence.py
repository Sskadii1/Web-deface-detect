"""Atomic evidence storage using random UUID filenames and disk checks."""

from __future__ import annotations

import errno
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any


class StorageWriteError(RuntimeError):
    """Raised when writing evidence/artifacts fails (including ENOSPC)."""


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p, 0o700)
    except OSError:
        pass
    return p


def _restrict_file_mode(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def atomic_write_bytes(dest_path: str | Path, data: bytes) -> Path:
    """Atomically write bytes via temp file + fsync + os.replace."""
    dest = Path(dest_path)
    ensure_dir(dest.parent)
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        _restrict_file_mode(dest)
        return dest
    except OSError as exc:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        if exc.errno == errno.ENOSPC:
            raise StorageWriteError(f"Disk full while writing {dest}: {exc}") from exc
        raise StorageWriteError(f"Failed writing {dest}: {exc}") from exc


def atomic_write_text(dest_path: str | Path, text: str) -> Path:
    return atomic_write_bytes(dest_path, text.encode("utf-8"))


def atomic_write_json(dest_path: str | Path, payload: Any) -> Path:
    return atomic_write_text(dest_path, json.dumps(payload, indent=2, ensure_ascii=False))


def append_jsonl_line(dest_path: str | Path, payload: dict[str, Any]) -> Path:
    """Append a single JSONL record with fsync."""
    dest = Path(dest_path)
    ensure_dir(dest.parent)
    line = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        with open(dest, "ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        _restrict_file_mode(dest)
        return dest
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise StorageWriteError(f"Disk full while appending to {dest}: {exc}") from exc
        raise StorageWriteError(f"Failed appending to {dest}: {exc}") from exc


def random_evidence_path(evidence_dir: str | Path, ext: str) -> Path:
    """Allocate a random UUID-based filename (never includes target URL)."""
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    d = ensure_dir(evidence_dir)
    return d / f"{uuid.uuid4().hex}{clean_ext}"


def check_free_space(path: str | Path, min_free_bytes: int = 10 * 1024 * 1024) -> tuple[bool, int]:
    """Return (ok, free_bytes) for the filesystem containing path."""
    target = Path(path)
    probe = target if target.exists() else target.parent
    ensure_dir(probe)
    usage = shutil.disk_usage(probe)
    return usage.free >= min_free_bytes, int(usage.free)
