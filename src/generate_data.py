"""Deterministic sample-data generator.

Writes mock OCR output (Markdown / text / JSON), the PO + Goods Receipt ledger and an
invoice payment history. Every document is tied to one business scenario so the test
suite can assert the exact expected routing decision.

Run:  python -m src.generate_data
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
CENTS = Decimal("0.01")

# ---- Reference ledger: PO lines joined with goods receipts --------------------------
# (po_number, vendor, sku, description, ordered_qty, unit_price, received_qty, currency)
PO_LEDGER: List[Tuple] = [
    ("PO-5001", "Acme Industrial Supply", "BLT-100", "Hex bolt M8", 100, "0.45", 100, "USD"),
    ("PO-5001", "Acme Industrial Supply", "WSH-200", "Flat washer M8", 200, "0.10", 200, "USD"),
    ("PO-5002", "Northwind Packaging", "BOX-310", "Shipping carton 12x12", 50, "12.00", 50, "USD"),
    ("PO-5003", "Globex Electronics", "CAB-USB", "USB-C cable 1m", 40, "8.50", 40, "USD"),
    ("PO-5004", "Acme Industrial Supply", "PAL-400", "Wooden pallet", 30, "22.00", 20, "USD"),
    ("PO-5005", "Initech Office Supplies", "PEN-BLU", "Ballpoint pen blue", 500, "0.80", 500, "USD"),
    ("PO-5006", "Globex Electronics", "MON-24", "24in monitor", 10, "150.00", 10, "USD"),
]

# Invoices already paid in the ERP (duplicate detection against history).
INVOICE_HISTORY: List[Tuple] = [
    ("Northwind Packaging", "INV-0900", "2026-10-02"),
    ("Globex Electronics", "INV-0877", "2026-09-18"),
]


@dataclass
class Spec:
    """One mock invoice document plus the decision the rules engine must reach."""

    filename: str
    invoice_id: str
    vendor: str
    po_number: Optional[str]
    date: str
    lines: List[Tuple[str, str, int, str]]  # sku, description, qty, unit_price
    tax_rate: str
    expected: str  # AUTO_APPROVED | NEEDS_REVIEW
    expected_codes: List[str] = field(default_factory=list)
    tax_amount_override: Optional[str] = None  # inject a tax math error


SPECS: List[Spec] = [
    Spec("inv_1001_acme.md", "INV-1001", "Acme Industrial Supply", "PO-5001", "2026-11-03",
         [("BLT-100", "Hex bolt M8", 100, "0.45"), ("WSH-200", "Flat washer M8", 200, "0.10")],
         "8.0", "AUTO_APPROVED"),
    Spec("inv_2002_northwind.json", "INV-2002", "Northwind Packaging", "PO-5002", "2026-11-04",
         [("BOX-310", "Shipping carton 12x12", 50, "12.00")],
         "7.0", "AUTO_APPROVED"),
    Spec("inv_3006_globex.txt", "INV-3006", "Globex Electronics", "PO-5006", "2026-11-05",
         [("MON-24", "24in monitor", 10, "152.00")],  # +1.33%: inside the 2% tolerance
         "8.0", "AUTO_APPROVED"),
    Spec("inv_3003_globex.txt", "INV-3003", "Globex Electronics", "PO-5003", "2026-11-05",
         [("CAB-USB", "USB-C cable 1m", 40, "9.00")],  # +5.88% price variance
         "8.0", "NEEDS_REVIEW", ["PRICE_VARIANCE"]),
    Spec("inv_1004_acme.md", "INV-1004", "Acme Industrial Supply", "PO-5004", "2026-11-06",
         [("PAL-400", "Wooden pallet", 30, "22.00")],  # billed 30, only 20 received
         "8.0", "NEEDS_REVIEW", ["QTY_EXCEEDS_RECEIPT"]),
    Spec("inv_1005_initech.txt", "INV-1005", "Initech Office Supplies", None, "2026-11-06",
         [("PEN-BLU", "Ballpoint pen blue", 500, "0.80")],  # no PO reference
         "8.0", "NEEDS_REVIEW", ["MISSING_PO"]),
    Spec("inv_1001_acme_resend.json", "INV-1001", "Acme Industrial Supply", "PO-5001", "2026-11-07",
         [("BLT-100", "Hex bolt M8", 100, "0.45"), ("WSH-200", "Flat washer M8", 200, "0.10")],
         "8.0", "NEEDS_REVIEW",  # same ID as INV-1001; also re-bills qty already consumed
         ["DUPLICATE_INVOICE", "QTY_EXCEEDS_RECEIPT", "QTY_EXCEEDS_RECEIPT"]),
    Spec("inv_0900_northwind.md", "INV-0900", "Northwind Packaging", "PO-5002", "2026-11-07",
         [("BOX-310", "Shipping carton 12x12", 50, "12.00")],
         "7.0", "NEEDS_REVIEW", ["DUPLICATE_INVOICE"]),  # already paid per history
    Spec("inv_5005_initech.txt", "INV-5005", "Initech Office Supplies", "PO-5005", "2026-11-08",
         [("PEN-BLU", "Ballpoint pen blue", 500, "0.80")],
         "8.0", "NEEDS_REVIEW", ["TAX_MATH_ERROR"], tax_amount_override="40.00"),  # 8% of 400 = 32
    Spec("inv_6009_globex.md", "INV-6009", "Globex Electronics", "PO-9999", "2026-11-09",
         [("CAB-USB", "USB-C cable 1m", 10, "8.50")],  # PO does not exist
         "8.0", "NEEDS_REVIEW", ["PO_NOT_FOUND"]),
]


def _money(x: Decimal) -> Decimal:
    return x.quantize(CENTS, rounding=ROUND_HALF_UP)


def totals(spec: Spec) -> Dict[str, Decimal]:
    line_totals = [_money(Decimal(q) * Decimal(p)) for _, _, q, p in spec.lines]
    subtotal = sum(line_totals, Decimal("0"))
    tax = (Decimal(spec.tax_amount_override) if spec.tax_amount_override
           else _money(subtotal * Decimal(spec.tax_rate) / 100))
    return {"line_totals": line_totals, "subtotal": subtotal, "tax": tax, "total": subtotal + tax}


# ---- Renderers (simulated OCR output) -----------------------------------------------
def render_md(s: Spec) -> str:
    t = totals(s)
    rows = "\n".join(
        f"| {sku} | {desc} | {q} | {p} | {lt} |"
        for (sku, desc, q, p), lt in zip(s.lines, t["line_totals"])
    )
    po = f"**PO Number:** {s.po_number}\n" if s.po_number else ""
    return (
        f"# INVOICE\n\n**Vendor:** {s.vendor}\n**Invoice No:** {s.invoice_id}\n"
        f"**Invoice Date:** {s.date}\n{po}**Currency:** USD\n\n"
        f"| SKU | Description | Qty | Unit Price | Line Total |\n"
        f"|-----|-------------|-----|------------|------------|\n{rows}\n\n"
        f"Subtotal: {t['subtotal']}\nTax ({s.tax_rate}%): {t['tax']}\nTotal: {t['total']}\n"
    )


def render_txt(s: Spec) -> str:
    t = totals(s)
    rows = "\n".join(
        f"{sku} | {desc} | {q} | ${p} | ${lt}"
        for (sku, desc, q, p), lt in zip(s.lines, t["line_totals"])
    )
    po = f"PO Number: {s.po_number}\n" if s.po_number else ""
    return (
        f"INVOICE\nVendor: {s.vendor}\nInvoice No: {s.invoice_id}\nInvoice Date: {s.date}\n"
        f"{po}Currency: USD\n\nITEMS (SKU | Description | Qty | Unit Price | Line Total)\n{rows}\n\n"
        f"Subtotal: ${t['subtotal']}\nTax ({s.tax_rate}%): ${t['tax']}\nTotal Due: ${t['total']}\n"
    )


def render_json(s: Spec) -> str:
    t = totals(s)
    doc = {
        "vendor_name": s.vendor,
        "invoice_number": s.invoice_id,
        "date": s.date,
        "purchase_order": s.po_number,
        "currency": "USD",
        "items": [
            {"item_code": sku, "desc": desc, "qty": q, "price": p, "amount": str(lt)}
            for (sku, desc, q, p), lt in zip(s.lines, t["line_totals"])
        ],
        "subtotal": str(t["subtotal"]),
        "tax_rate": s.tax_rate,
        "tax": str(t["tax"]),
        "total_due": str(t["total"]),
    }
    return json.dumps(doc, indent=2) + "\n"


RENDERERS = {".md": render_md, ".txt": render_txt, ".json": render_json}


def generate(out_root: Path = ROOT / "data") -> None:
    raw = out_root / "raw_docs"
    raw.mkdir(parents=True, exist_ok=True)
    for old in raw.iterdir():
        if old.suffix in RENDERERS:
            old.unlink()
    for spec in SPECS:
        (raw / spec.filename).write_text(RENDERERS[Path(spec.filename).suffix](spec))

    with (out_root / "reference_po.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["po_number", "vendor", "sku", "description", "ordered_qty",
                    "unit_price", "received_qty", "currency"])
        w.writerows(PO_LEDGER)

    with (out_root / "invoice_history.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vendor", "invoice_id", "paid_date"])
        w.writerows(INVOICE_HISTORY)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    generate(args.out)
    print(f"Generated {len(SPECS)} mock documents + ledger in {args.out}")
