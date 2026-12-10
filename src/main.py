"""CLI entry point.  python -m src.main --mock"""
from __future__ import annotations

import argparse
from pathlib import Path

from .env import load_dotenv
import sys

from .extractor import LLMAuthError
from .pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description="AI intake + 3-way match automation")
    ap.add_argument("--mock", action="store_true", help="offline deterministic extractor (no API key)")
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "raw_docs")
    ap.add_argument("--po", type=Path, default=ROOT / "data" / "reference_po.csv")
    ap.add_argument("--history", type=Path, default=ROOT / "data" / "invoice_history.csv")
    ap.add_argument("--output", type=Path, default=ROOT / "output")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")  # only the CLI reads .env; library code uses os.environ

    try:
        s = run_pipeline(a.input, a.po, a.history, a.output, mock=a.mock)
    except LLMAuthError as exc:
        print(f"ABORTED: {exc}. Check GEMINI_API_KEY in .env (no documents were routed).", file=sys.stderr)
        return 2
    print(f"{'FILE':32} {'INVOICE':10} {'DECISION':14} CODES")
    for r in s["results"]:
        print(f"{r['file']:32} {str(r['invoice_id']):10} {r['decision']:14} {','.join(r['issue_codes'])}")
    print(f"\n{s['documents']} docs | {s['auto_approved']} auto-approved "
          f"({s['straight_through_rate_pct']}% straight-through) | {s['needs_review']} to review | "
          f"~{s['estimated_minutes_saved']} min saved (assumption-based)")
    print(f"Output: {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
