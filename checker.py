"""Thin CLI entrypoint for Web-deface-detect.

Zero side effects on import: does not load TensorFlow, models, or create directories.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from web_deface_detect.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
