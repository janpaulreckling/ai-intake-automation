"""Minimal .env loader (no extra dependency). Existing environment variables win."""
from __future__ import annotations

import os
import re
from pathlib import Path


def load_dotenv(path: Path) -> None:
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export"):].lstrip()  # shell-style "export KEY=value"
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if val[:1] in ("'", '"'):
            # Quoted: the value runs to the matching closing quote; anything after it is a comment.
            end = val.find(val[0], 1)
            val = val[1:end] if end != -1 else val[1:]
        else:
            # Unquoted: an inline comment starts at whitespace followed by '#'.
            val = re.split(r"\s#", " " + val, maxsplit=1)[0].strip()
        if key and val:
            os.environ.setdefault(key, val)
