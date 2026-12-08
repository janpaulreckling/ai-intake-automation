"""Minimal .env loader (no extra dependency). Existing environment variables win."""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path) -> None:
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        val = val.split(" #")[0].strip().strip("\"'")
        if key.strip() and val:
            os.environ.setdefault(key.strip(), val)
