"""Convert the Northwind invoice texts (AyoubChLin/CompanyDocuments, Apache-2.0) into this
pipeline's input format, with labelled defects for a measurable test.

Source: https://huggingface.co/datasets/AyoubChLin/CompanyDocuments (data/train parquet).
This script is a one-off developer tool. It needs pyarrow, which is NOT in requirements.txt,
so the pipeline itself and its tests never depend on it.

Usage:
    pip install pyarrow
    python scripts/northwind_to_pipeline.py --parquet PATH/train-00000-of-00001.parquet \
        --out data/northwind_sample --limit 120

Assumptions, all deliberate and documented in the README:
  * The Northwind invoices are re-labelled as vendor "Northwind Traders", currency USD.
    The source does not state a currency.
  * Invoices carry no tax in the source, so tax is written as 0.0%.
  * The source has no purchase orders and no goods receipts. Both are synthesised from the
    invoice lines: the PO mirrors the billed lines and receipts equal the billed quantities,
    so a clean invoice matches exactly.
  * Defects are injected by position (not randomly), so every run gives the same labels:
      index % 12 == 5  -> PO unit price 5% higher than billed   -> PRICE_VARIANCE
      index % 15 == 7  -> goods received one unit less          -> QTY_EXCEEDS_RECEIPT
      index % 20 == 9  -> PO reference removed from the invoice -> MISSING_PO
    Index 5, 7 and 9 would overlap, so the first matching rule wins in the order listed.
"""
from __future__ import annotations

import argparse
import csv
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import List, Optional, Tuple

TWO_DP = Decimal("0.01")
_LINE = re.compile(r"^\s*\d+(\.\d+)?\s*$")  # plain number, used to validate parsed cells


def _money(value: Decimal) -> str:
    return str(value.quantize(TWO_DP, rounding=ROUND_HALF_UP))


def parse_invoice(text: str) -> Optional[dict]:
    """Return {'order_id', 'order_date', 'lines': [(sku, description, qty, price)], 'total'}.

    Multi-page invoices repeat the item header and a 'Page N' footer, so items are collected
    across every page. Returns None if the layout is not recognised."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    order_id = order_date = total = None
    items: List[str] = []
    in_items, after_total = False, False
    for i, line in enumerate(lines):
        if line.startswith("Order ID:"):
            order_id = line.split(":", 1)[1].strip()
        elif line.startswith("Order Date:"):
            order_date = line.split(":", 1)[1].strip()
        elif line == "Unit Price":
            in_items = True
        elif line.startswith("Page ") or line == "TotalPrice":
            in_items = False
            if line == "TotalPrice":
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                total = nxt
                break
        elif in_items:
            items.append(line)
    if not (order_id and order_date and total) or len(items) % 4:
        return None
    rows = []
    for k in range(0, len(items), 4):
        sku, name, qty, price = items[k:k + 4]
        if not (_LINE.match(qty) and _LINE.match(price)):
            return None
        if "." in price and len(price.split(".")[1]) > 2:
            return None  # would hit the 3-decimal review rule; keep the sample clean
        rows.append((sku, name, Decimal(qty), Decimal(price)))
    return {"order_id": order_id, "order_date": order_date, "lines": rows,
            "total": Decimal(total)}


def defect_for(index: int) -> str:
    if index % 12 == 5:
        return "PRICE_VARIANCE"
    if index % 15 == 7:
        return "QTY_EXCEEDS_RECEIPT"
    if index % 20 == 9:
        return "MISSING_PO"
    return "NONE"


def render_markdown(inv: dict, po_number: str, with_po: bool) -> str:
    subtotal = sum(q * p for _, _, q, p in inv["lines"])
    head = [
        "# INVOICE", "",
        "**Vendor:** Northwind Traders",
        f"**Invoice No:** INV-{inv['order_id']}",
        f"**Invoice Date:** {inv['order_date']}",
    ]
    if with_po:
        head.append(f"**PO Number:** {po_number}")
    head.append("**Currency:** USD")
    table = ["", "| SKU | Description | Qty | Unit Price | Line Total |",
             "|-----|-------------|-----|------------|------------|"]
    for sku, name, q, p in inv["lines"]:
        table.append(f"| NW-{sku} | {name} | {q} | {_money(p)} | {_money(q * p)} |")
    tail = ["", f"Subtotal: {_money(subtotal)}", "Tax (0.0%): 0.00",
            f"Total: {_money(subtotal)}", ""]
    return "\n".join(head + table + tail)


def build(parquet: Path, out: Path, limit: Optional[int]) -> dict:
    import pyarrow.parquet as pq  # dev-only dependency, imported lazily

    data = pq.read_table(parquet).to_pydict()
    invoices = []
    for i, kind in enumerate(data["document_type"]):
        if kind == "Invoices":
            parsed = parse_invoice(data["file_content"][i])
            if parsed:
                invoices.append(parsed)
    invoices.sort(key=lambda inv: int(inv["order_id"]))
    if limit:
        invoices = invoices[:limit]

    raw = out / "raw_docs"
    raw.mkdir(parents=True, exist_ok=True)
    for old in raw.glob("*.md"):
        old.unlink()  # regenerate cleanly, never leave stale files behind

    po_rows, expected = [], []
    for index, inv in enumerate(invoices):
        defect = defect_for(index)
        po_number = f"PO-{inv['order_id']}"
        file_name = f"inv_{inv['order_id']}_northwind.md"
        (raw / file_name).write_text(
            render_markdown(inv, po_number, with_po=defect != "MISSING_PO") + "\n",
            encoding="utf-8")
        for sku, name, q, p in inv["lines"]:
            po_price = p * Decimal("1.05") if defect == "PRICE_VARIANCE" else p
            received = q - 1 if defect == "QTY_EXCEEDS_RECEIPT" else q
            po_rows.append({
                "po_number": po_number, "vendor": "Northwind Traders", "sku": f"NW-{sku}",
                "description": name, "ordered_qty": str(q),
                "unit_price": _money(po_price), "received_qty": str(received),
                "currency": "USD",
            })
        expected.append({"file": file_name, "invoice_id": f"INV-{inv['order_id']}",
                         "expected_issue": defect})

    with (out / "reference_po.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(po_rows[0].keys()))
        w.writeheader()
        w.writerows(po_rows)
    with (out / "invoice_history.csv").open("w", newline="", encoding="utf-8") as f:
        f.write("vendor,invoice_id,paid_date\n")
    with (out / "expected.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "invoice_id", "expected_issue"])
        w.writeheader()
        w.writerows(expected)
    return {"invoices": len(invoices), "po_lines": len(po_rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/northwind_sample"))
    ap.add_argument("--limit", type=int, default=0, help="0 = all invoices")
    args = ap.parse_args()
    stats = build(args.parquet, args.out, args.limit or None)
    print(f"Wrote {stats['invoices']} invoices, {stats['po_lines']} PO lines to {args.out}")


if __name__ == "__main__":
    main()
