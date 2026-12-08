from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pytest

from src.schemas import Invoice, LineItem
from src.validator import (AUTO_APPROVED, NEEDS_REVIEW, PurchaseOrder, POLine, dup_key,
                           validate_invoice)

PO = PurchaseOrder("PO-1", "Acme", "USD", {"A": POLine("A", D(100), D("10.00"), D(80))})
LEDGER = {"PO-1": PO}


def make(qty=80, price="10.00", po="PO-1", vendor="Acme", ccy="USD", tax_amount=None, sku="A"):
    lt = D(qty) * D(price)
    sub = lt
    tax = D(tax_amount) if tax_amount is not None else (sub * D("8") / 100).quantize(D("0.01"))
    return Invoice(invoice_id="I-1", vendor=vendor, po_number=po, invoice_date=date(2026, 11, 1),
                   currency=ccy, subtotal=sub, tax_rate=D("8"), tax_amount=tax, total=sub + tax,
                   line_items=[LineItem(sku=sku, quantity=qty, unit_price=price, line_total=lt)])


def codes(inv, seen=None):
    return [i.code for i in validate_invoice(inv, LEDGER, seen or set()).issues]


def test_happy_path():
    assert validate_invoice(make(), LEDGER, set()).decision == AUTO_APPROVED


@pytest.mark.parametrize("price,ok", [("10.20", True), ("9.80", True), ("10.21", False), ("9.79", False)])
def test_price_tolerance_boundary(price, ok):
    assert (codes(make(price=price)) == []) is ok


def test_qty_over_receipt():
    assert codes(make(qty=81)) == ["QTY_EXCEEDS_RECEIPT"]
    assert codes(make(qty=79)) == []  # under-billing a partial receipt is fine


def test_missing_and_unknown_po():
    assert codes(make(po=None)) == ["MISSING_PO"]
    assert codes(make(po="PO-404")) == ["PO_NOT_FOUND"]


def test_duplicate():
    assert codes(make(), {dup_key("acme ", "i-1")}) == ["DUPLICATE_INVOICE"]


def test_tax_math():
    got = codes(make(tax_amount="9.99"))
    assert "TAX_MATH_ERROR" in got


def test_header_and_sku_mismatches():
    assert codes(make(vendor="Other")) == ["VENDOR_MISMATCH"]
    assert codes(make(ccy="EUR")) == ["CURRENCY_MISMATCH"]
    assert codes(make(sku="Z")) == ["SKU_NOT_ON_PO"]


def test_multiple_root_causes_all_reported():
    got = codes(make(qty=90, price="12.00"))
    assert set(got) == {"PRICE_VARIANCE", "QTY_EXCEEDS_RECEIPT"}
    assert validate_invoice(make(qty=90, price="12.00"), LEDGER, set()).decision == NEEDS_REVIEW


def test_zero_po_price_is_flagged_not_silently_passed():
    zero = {"PO-1": PurchaseOrder("PO-1", "Acme", "USD", {"A": POLine("A", D(100), D("0"), D(80))})}
    got = [i.code for i in validate_invoice(make(), zero, set()).issues]
    assert got == ["PO_PRICE_INVALID"]


def test_prior_billed_qty_counts():
    res = validate_invoice(make(qty=30), LEDGER, set(), billed={("PO-1", "A"): D(60)})
    assert [i.code for i in res.issues] == ["QTY_EXCEEDS_RECEIPT"]
