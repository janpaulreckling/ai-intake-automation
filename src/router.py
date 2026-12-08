"""Routing + audit trail: ERP payloads for approvals, escalation tickets for exceptions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from .schemas import Invoice
from .validator import MatchResult

# root-cause code -> (owning team, recommended action)
PLAYBOOK: Dict[str, tuple] = {
    "DUPLICATE_INVOICE": ("AP Operations", "Do not pay. Confirm with vendor whether this is a resend; void the duplicate."),
    "MISSING_PO": ("Procurement", "Request PO number from vendor or requester; re-submit once linked."),
    "PO_NOT_FOUND": ("Procurement", "Verify the PO reference with the vendor; check for a typo or unissued PO."),
    "PRICE_VARIANCE": ("Procurement", "Compare to PO terms; approve variance or request a credit memo."),
    "QTY_EXCEEDS_RECEIPT": ("Receiving", "Confirm goods receipt; pay only received qty or wait for remaining delivery."),
    "PO_PRICE_INVALID": ("Procurement", "Fix the PO line price in the ERP; re-run the match."),
    "SKU_NOT_ON_PO": ("Procurement", "Confirm the item was authorized; amend PO or reject the line."),
    "VENDOR_MISMATCH": ("AP Operations", "Verify vendor master data and remit-to details before payment."),
    "CURRENCY_MISMATCH": ("AP Operations", "Confirm currency with vendor; request corrected invoice."),
    "TAX_MATH_ERROR": ("AP Operations", "Request corrected invoice; tax does not match the stated rate."),
    "LINE_TOTAL_ERROR": ("AP Operations", "Request corrected invoice; line math is wrong."),
    "SUBTOTAL_ERROR": ("AP Operations", "Request corrected invoice; subtotal does not foot."),
    "TOTAL_ERROR": ("AP Operations", "Request corrected invoice; total does not foot."),
    "EXTRACTION_FAILED": ("AP Operations", "Document unreadable or incomplete; key it manually or request a clean copy."),
}


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def write_erp_payload(out_dir: Path, stem: str, inv: Invoice, res: MatchResult) -> Path:
    path = out_dir / "approved" / f"{stem}.json"
    _write_json(path, {
        "schema_version": "1.0",
        "status": res.decision,
        "invoice": inv.model_dump(mode="json"),
        "three_way_match": {
            "po_number": inv.po_number,
            "lines": [m.model_dump() for m in res.matched_lines],
        },
    })
    return path


def write_ticket(out_dir: Path, stem: str, source: str, inv: Optional[Invoice], issues: List[dict]) -> Path:
    codes = sorted({i["code"] for i in issues})
    teams = sorted({PLAYBOOK[c][0] for c in codes if c in PLAYBOOK})
    ticket = {
        "ticket_id": f"EXC-{stem}",
        "status": "NEEDS_REVIEW",
        "source_file": source,
        "invoice_id": inv.invoice_id if inv else None,
        "vendor": inv.vendor if inv else None,
        "po_number": inv.po_number if inv else None,
        "total": str(inv.total) if inv else None,
        "root_causes": issues,
        "root_cause_codes": codes,
        "route_to": teams,
        "recommended_actions": {c: PLAYBOOK[c][1] for c in codes if c in PLAYBOOK},
    }
    _write_json(out_dir / "exceptions" / f"{stem}.json", ticket)

    md = [f"# Exception Ticket {ticket['ticket_id']}", "",
          f"- **Source:** `{source}`",
          f"- **Invoice:** {ticket['invoice_id'] or 'n/a'} | **Vendor:** {ticket['vendor'] or 'n/a'}"
          f" | **PO:** {ticket['po_number'] or 'none'} | **Total:** {ticket['total'] or 'n/a'}",
          f"- **Route to:** {', '.join(teams) or 'AP Operations'}", "",
          "## Root causes", "", "| Code | SKU | Expected | Actual | Detail |", "|---|---|---|---|---|"]
    for i in issues:
        md.append(f"| `{i['code']}` | {i.get('sku') or ''} | {i.get('expected') or ''} | "
                  f"{i.get('actual') or ''} | {i['message']} |")
    md += ["", "## Recommended actions", ""]
    md += [f"- `{c}` ({PLAYBOOK[c][0]}): {PLAYBOOK[c][1]}" for c in codes if c in PLAYBOOK]
    path = out_dir / "exceptions" / f"{stem}.md"
    path.write_text("\n".join(md) + "\n")
    return path
