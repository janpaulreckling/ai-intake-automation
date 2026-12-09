"""Render the static live-demo page (docs/index.html) from a finished run's summary.json.

Usage:  .venv/bin/python -m src.build_demo [--summary output/summary.json] [--out docs/index.html]

The page is generated from real pipeline output, so every number on it traces to summary.json.
No JavaScript, no external assets: it works as a GitHub Pages file and offline.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DECISION_LABEL = {"AUTO_APPROVED": "Auto-approved", "NEEDS_REVIEW": "Needs review"}
CODE_HINT = {
    "DUPLICATE_INVOICE": "Same vendor and invoice ID already paid or seen earlier in the batch",
    "MISSING_PO": "No purchase order reference on the invoice",
    "PO_NOT_FOUND": "Referenced PO is not in the ledger",
    "PRICE_VARIANCE": "Unit price differs from the PO by more than 2%",
    "QTY_EXCEEDS_RECEIPT": "Cumulative billed quantity exceeds goods received",
    "TAX_MATH_ERROR": "Tax does not match subtotal times rate",
    "LINE_TOTAL_ERROR": "Line total does not equal quantity times unit price",
    "SUBTOTAL_ERROR": "Subtotal does not foot to the lines",
    "TOTAL_ERROR": "Total does not foot to subtotal plus tax",
    "EXTRACTION_FAILED": "Document could not be parsed into the schema",
}


def _esc(value: object) -> str:
    return html.escape(str(value))


def render(summary: dict) -> str:
    docs = summary["documents"]
    approved = summary["auto_approved"]
    review = summary["needs_review"]
    rate = summary["straight_through_rate_pct"]
    minutes = summary["estimated_minutes_saved"]
    assumptions = summary.get("estimate_assumptions", {})

    causes = sorted(summary["root_cause_counts"].items(), key=lambda kv: (-kv[1], kv[0]))
    cause_rows = "\n".join(
        f'<tr><td><code>{_esc(code)}</code></td><td class="num">{n}</td>'
        f'<td class="muted">{_esc(CODE_HINT.get(code, ""))}</td></tr>'
        for code, n in causes
    )
    doc_rows = "\n".join(
        '<tr>'
        f'<td><code>{_esc(r["file"])}</code></td>'
        f'<td>{_esc(r["invoice_id"])}</td>'
        f'<td><span class="pill {"ok" if r["decision"] == "AUTO_APPROVED" else "warn"}">'
        f'{_esc(DECISION_LABEL.get(r["decision"], r["decision"]))}</span></td>'
        f'<td class="muted">{_esc(", ".join(r["issue_codes"]) or "none")}</td>'
        '</tr>'
        for r in summary["results"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Intake &amp; 3-Way Match: live demo</title>
<style>
  :root {{ --ink:#1f2328; --muted:#59636e; --line:#d8dee4; --bg:#ffffff; --soft:#f6f8fa;
          --ok:#1a7f37; --ok-bg:#dafbe1; --warn:#9a6700; --warn-bg:#fff8c5; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font:15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
         color:var(--ink); background:var(--bg); }}
  main {{ max-width:960px; margin:0 auto; padding:40px 24px 64px; }}
  h1 {{ font-size:28px; margin:0 0 6px; }}
  h2 {{ font-size:19px; margin:36px 0 12px; }}
  .lead {{ color:var(--muted); margin:0 0 24px; max-width:70ch; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }}
  .kpi {{ border:1px solid var(--line); border-radius:10px; padding:14px 16px; background:var(--soft); }}
  .kpi b {{ display:block; font-size:26px; }}
  .kpi span {{ color:var(--muted); font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; font-size:13px; }}
  td.num {{ text-align:right; width:60px; }}
  code {{ font:13px ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .muted {{ color:var(--muted); }}
  .pill {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; font-weight:600; }}
  .pill.ok {{ background:var(--ok-bg); color:var(--ok); }}
  .pill.warn {{ background:var(--warn-bg); color:var(--warn); }}
  .note {{ font-size:13px; color:var(--muted); margin-top:10px; }}
  @media (max-width:640px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
</style>
</head>
<body>
<main>
  <h1>AI Intake &amp; 3-Way Match</h1>
  <p class="lead">Each vendor invoice is read into structured fields, checked against its purchase order
  and goods receipt, then either approved for payment or sent to a reviewer with a root-cause code.
  The model only transcribes fields; all arithmetic and approval rules are deterministic.</p>

  <div class="kpis">
    <div class="kpi"><b>{docs}</b><span>invoices processed</span></div>
    <div class="kpi"><b>{approved}</b><span>auto-approved ({rate:.0f}% straight-through)</span></div>
    <div class="kpi"><b>{review}</b><span>routed to review with a cause</span></div>
    <div class="kpi"><b>~{minutes:.0f} min</b><span>estimated time saved (assumption-based)</span></div>
  </div>
  <p class="note">Synthetic sample data. The time saving uses planning assumptions:
  {assumptions.get("manual_min_per_doc", "n/a")} min manual handling per document and
  {assumptions.get("review_min_per_exception", "n/a")} min per reviewed exception. It is not measured.</p>

  <h2>Why invoices went to review</h2>
  <table>
    <tr><th>Root cause</th><th class="num">Count</th><th>Meaning</th></tr>
    {cause_rows}
  </table>

  <h2>Every document and its decision</h2>
  <table>
    <tr><th>File</th><th>Invoice</th><th>Decision</th><th>Issue codes</th></tr>
    {doc_rows}
  </table>

  <p class="note">Generated from <code>output/summary.json</code> by <code>src/build_demo.py</code>.
  Source: <a href="https://github.com/janpaulreckling/ai-intake-automation">github.com/janpaulreckling/ai-intake-automation</a>.</p>
</main>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=ROOT / "output" / "summary.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "index.html")
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(summary), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
