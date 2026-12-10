"""Orchestration: raw docs -> extract -> 3-way match -> route -> audit log."""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Optional

from .extractor import ExtractionError, extract_invoice
from .router import write_erp_payload, write_ticket
from .validator import (AUTO_APPROVED, NEEDS_REVIEW, Thresholds, dup_key,
                        load_invoice_history, load_po_ledger, validate_invoice)

SUPPORTED = {".md", ".txt", ".json"}

# Illustrative planning assumptions (NOT measured): minutes of human work per document.
MANUAL_MIN_PER_DOC = 6.0      # key in + look up PO/receipt + check math, fully manual
REVIEW_MIN_PER_EXCEPTION = 4.0  # analyst triage of an auto-routed, pre-diagnosed exception


def run_pipeline(raw_dir: Path, po_csv: Path, history_csv: Path, out_dir: Path, mock: bool = True,
                 thresholds: Thresholds = Thresholds(),
                 now: Optional[Callable[[], datetime]] = None) -> Dict:
    now = now or (lambda: datetime.now(timezone.utc))
    ledger = load_po_ledger(po_csv)
    seen, billed = load_invoice_history(history_csv)  # history file is read-only input
    run_id = uuid.uuid4().hex[:12]

    for sub in ("approved", "exceptions"):  # drop stale results from a previous run
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    (out_dir / "summary.json").unlink(missing_ok=True)  # an aborted run must not leave an old summary behind
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "audit_log.jsonl"

    results, codes = [], Counter()
    with audit_path.open("a") as audit:  # append: the audit trail spans runs
        for doc in sorted(p for p in Path(raw_dir).iterdir() if p.suffix in SUPPORTED):
            text = doc.read_text()
            stem = f"{doc.stem}_{doc.suffix[1:]}"  # keeps inv_1.md / inv_1.txt distinct
            event = {"run_id": run_id, "ts": now().isoformat(), "source_file": doc.name,
                                     "sha256": hashlib.sha256(text.encode()).hexdigest(),
                                     "extraction_mode": "mock" if mock else "llm"}
            try:
                inv = extract_invoice(text, mock=mock)
            except ExtractionError as exc:
                issues = [{"code": "EXTRACTION_FAILED", "message": str(exc)}]
                out = write_ticket(out_dir, stem, doc.name, None, issues)
                decision, issue_codes = NEEDS_REVIEW, ["EXTRACTION_FAILED"]
                event.update(invoice_id=None)
            else:
                res = validate_invoice(inv, ledger, seen, thresholds, billed)
                seen.add(dup_key(inv.vendor, inv.invoice_id))
                decision, issue_codes = res.decision, [i.code for i in res.issues]
                if decision == AUTO_APPROVED:
                    for li in inv.line_items:  # only approved invoices consume receipt qty
                        billed[(inv.po_number, li.sku)] = billed.get((inv.po_number, li.sku), 0) + li.quantity
                    out = write_erp_payload(out_dir, stem, inv, res)
                else:
                    out = write_ticket(out_dir, stem, doc.name, inv, [i.model_dump() for i in res.issues])
                event.update(invoice_id=inv.invoice_id)
            codes.update(issue_codes)
            event.update(decision=decision, issue_codes=issue_codes, output=str(out.relative_to(out_dir)))
            audit.write(json.dumps(event, sort_keys=True) + "\n")
            results.append({"file": doc.name, "invoice_id": event["invoice_id"],
                            "decision": decision, "issue_codes": issue_codes})

    total = len(results)
    approved = sum(r["decision"] == AUTO_APPROVED for r in results)
    exceptions = total - approved
    manual = total * MANUAL_MIN_PER_DOC
    automated = exceptions * REVIEW_MIN_PER_EXCEPTION
    summary = {
        "documents": total, "auto_approved": approved, "needs_review": exceptions,
        "straight_through_rate_pct": round(100 * approved / total, 1) if total else 0.0,
        "root_cause_counts": dict(sorted(codes.items())),
        "estimated_minutes_saved": round(manual - automated, 1),
        "estimate_assumptions": {"manual_min_per_doc": MANUAL_MIN_PER_DOC,
                                 "review_min_per_exception": REVIEW_MIN_PER_EXCEPTION,
                                 "note": "planning assumptions, not measured"},
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
