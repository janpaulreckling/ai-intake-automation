"""Deterministic business-rules engine: 3-way match (PO vs. Invoice vs. Goods Receipt).

No LLM is involved here. All money math uses Decimal and every rule returns an exact,
machine-readable root-cause code. The final decision is AUTO_APPROVED only when zero
issues are raised.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from pydantic import BaseModel

from .schemas import Invoice

AUTO_APPROVED = "AUTO_APPROVED"
NEEDS_REVIEW = "NEEDS_REVIEW"
CENTS = Decimal("0.01")


@dataclass(frozen=True)
class Thresholds:
    """Business-owned tolerances. Change here; the engine and tests follow."""

    price_tolerance_pct: Decimal = Decimal("2.0")   # |invoice - PO| / PO, per unit
    qty_tolerance_pct: Decimal = Decimal("0")       # billed qty above received qty
    money_tolerance: Decimal = Decimal("0.02")      # rounding slack for sums / tax


class Issue(BaseModel):
    code: str
    message: str
    sku: Optional[str] = None
    expected: Optional[str] = None
    actual: Optional[str] = None


class MatchLine(BaseModel):
    sku: str
    invoiced_qty: str
    received_qty: str
    po_unit_price: str
    invoice_unit_price: str
    price_variance_pct: str


class MatchResult(BaseModel):
    decision: str
    issues: List[Issue]
    matched_lines: List[MatchLine] = []


# ---- reference data -----------------------------------------------------------------
@dataclass(frozen=True)
class POLine:
    sku: str
    ordered_qty: Decimal
    unit_price: Decimal
    received_qty: Decimal


@dataclass(frozen=True)
class PurchaseOrder:
    po_number: str
    vendor: str
    currency: str
    lines: Dict[str, POLine]


def load_po_ledger(path: Path) -> Dict[str, PurchaseOrder]:
    lines: Dict[str, Dict[str, POLine]] = defaultdict(dict)
    meta: Dict[str, Tuple[str, str]] = {}
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            po = r["po_number"].strip().upper()
            sku = r["sku"].strip().upper()
            meta[po] = (r["vendor"].strip(), r["currency"].strip().upper())
            lines[po][sku] = POLine(sku, Decimal(r["ordered_qty"]), Decimal(r["unit_price"]),
                                    Decimal(r["received_qty"]))
    return {po: PurchaseOrder(po, meta[po][0], meta[po][1], lines[po]) for po in lines}


def dup_key(vendor: str, invoice_id: str) -> Tuple[str, str]:
    return vendor.strip().lower(), invoice_id.strip().upper()


BilledQty = Dict[Tuple[str, str], Decimal]  # (PO, SKU) -> qty already invoiced


def load_invoice_history(path: Path) -> Tuple[Set[Tuple[str, str]], BilledQty]:
    """Read-only history of paid invoices: duplicate keys + qty already billed per (PO, SKU).

    Optional columns po_number, sku, qty (one row per invoice line) feed the cumulative
    billing check; rows without them only feed duplicate detection.
    """
    seen: Set[Tuple[str, str]] = set()
    billed: BilledQty = defaultdict(lambda: Decimal("0"))
    p = Path(path)
    if not p.exists():
        return seen, billed
    with p.open(newline="") as f:
        for r in csv.DictReader(f):
            seen.add(dup_key(r["vendor"], r["invoice_id"]))
            if (r.get("po_number") or "").strip() and (r.get("sku") or "").strip() and (r.get("qty") or "").strip():
                billed[(r["po_number"].strip().upper(), r["sku"].strip().upper())] += Decimal(r["qty"])
    return seen, billed


def _q(x: Decimal) -> Decimal:
    return x.quantize(CENTS, rounding=ROUND_HALF_UP)


# ---- the rules ----------------------------------------------------------------------
def validate_invoice(
    inv: Invoice,
    ledger: Dict[str, PurchaseOrder],
    seen: Set[Tuple[str, str]],
    th: Thresholds = Thresholds(),
    billed: Optional[BilledQty] = None,
) -> MatchResult:
    """Run every rule and collect all root causes (no short-circuit, so reviewers see the full picture).

    `billed` is qty already invoiced per (PO, SKU) from history and earlier approved invoices
    in the batch; the caller updates it after each approval.
    """
    billed = billed if billed is not None else {}
    issues: List[Issue] = []
    matched: List[MatchLine] = []

    # R1 duplicate invoice (history + earlier documents in this batch)
    if dup_key(inv.vendor, inv.invoice_id) in seen:
        issues.append(Issue(code="DUPLICATE_INVOICE",
                            message=f"Invoice {inv.invoice_id} from {inv.vendor} was already processed or paid."))

    # R2 internal arithmetic (independent of the PO)
    for li in inv.line_items:
        exp = _q(li.quantity * li.unit_price)
        if abs(exp - li.line_total) > th.money_tolerance:
            issues.append(Issue(code="LINE_TOTAL_ERROR", sku=li.sku,
                                message=f"Line total does not equal qty x unit price for {li.sku}.",
                                expected=str(exp), actual=str(li.line_total)))
    line_sum = sum((li.line_total for li in inv.line_items), Decimal("0"))
    if abs(line_sum - inv.subtotal) > th.money_tolerance:
        issues.append(Issue(code="SUBTOTAL_ERROR", message="Subtotal does not equal the sum of line totals.",
                            expected=str(_q(line_sum)), actual=str(inv.subtotal)))
    if inv.tax_rate is not None:
        exp_tax = _q(inv.subtotal * inv.tax_rate / 100)
        if abs(exp_tax - inv.tax_amount) > th.money_tolerance:
            issues.append(Issue(code="TAX_MATH_ERROR",
                                message=f"Tax amount does not equal subtotal x {inv.tax_rate}%.",
                                expected=str(exp_tax), actual=str(inv.tax_amount)))
    if abs(inv.subtotal + inv.tax_amount - inv.total) > th.money_tolerance:
        issues.append(Issue(code="TOTAL_ERROR", message="Total does not equal subtotal + tax.",
                            expected=str(_q(inv.subtotal + inv.tax_amount)), actual=str(inv.total)))

    # R3 PO reference
    po: Optional[PurchaseOrder] = None
    if not inv.po_number:
        issues.append(Issue(code="MISSING_PO", message="Invoice carries no PO number; cannot 3-way match."))
    elif inv.po_number not in ledger:
        issues.append(Issue(code="PO_NOT_FOUND", message=f"PO {inv.po_number} does not exist in the PO ledger.",
                            actual=inv.po_number))
    else:
        po = ledger[inv.po_number]

    # R4 header match + R5 line-level 3-way match
    if po is not None:
        if po.vendor.lower() != inv.vendor.strip().lower():
            issues.append(Issue(code="VENDOR_MISMATCH", message="Invoice vendor differs from PO vendor.",
                                expected=po.vendor, actual=inv.vendor))
        if po.currency != inv.currency:
            issues.append(Issue(code="CURRENCY_MISMATCH", message="Invoice currency differs from PO currency.",
                                expected=po.currency, actual=inv.currency))

        qty_by_sku: Dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
        for li in inv.line_items:
            qty_by_sku[li.sku] += li.quantity

        for li in inv.line_items:
            pl = po.lines.get(li.sku)
            if pl is None:
                issues.append(Issue(code="SKU_NOT_ON_PO", sku=li.sku,
                                    message=f"{li.sku} is not a line on {po.po_number}."))
                continue
            if pl.unit_price <= 0:
                issues.append(Issue(code="PO_PRICE_INVALID", sku=li.sku,
                                    message=f"PO unit price for {li.sku} is zero or negative; variance cannot be computed.",
                                    expected="> 0", actual=str(pl.unit_price)))
                var = Decimal("0")
            else:
                var = (li.unit_price - pl.unit_price) / pl.unit_price * 100
            if pl.unit_price > 0 and abs(var) > th.price_tolerance_pct:
                issues.append(Issue(code="PRICE_VARIANCE", sku=li.sku,
                                    message=f"Unit price off PO by {var:.2f}% (tolerance {th.price_tolerance_pct}%).",
                                    expected=str(pl.unit_price), actual=str(li.unit_price)))
            allowed = pl.received_qty * (1 + th.qty_tolerance_pct / 100)
            prior = billed.get((po.po_number, li.sku), Decimal("0"))
            cumulative = prior + qty_by_sku[li.sku]
            if cumulative > allowed:
                issues.append(Issue(code="QTY_EXCEEDS_RECEIPT", sku=li.sku,
                                    message=(f"Cumulative billed qty for {li.sku} exceeds goods received "
                                             f"({prior} already billed + {qty_by_sku[li.sku]} on this invoice)."),
                                    expected=f"<= {allowed} received", actual=str(cumulative)))
            matched.append(MatchLine(sku=li.sku, invoiced_qty=str(li.quantity),
                                     received_qty=str(pl.received_qty), po_unit_price=str(pl.unit_price),
                                     invoice_unit_price=str(li.unit_price),
                                     price_variance_pct=f"{var:.2f}"))

    return MatchResult(decision=NEEDS_REVIEW if issues else AUTO_APPROVED, issues=issues,
                       matched_lines=matched)
