"""Structured extraction: unstructured document text -> validated `Invoice`.

Two interchangeable backends behind one function:
  * mock=True  : deterministic rule-based parser, offline, zero cost (CI / demos).
  * mock=False : Anthropic API. The model only *transcribes* fields; every number is
                 re-validated by Pydantic and all math is done later by the rules engine.
"""
from __future__ import annotations

import json
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from .schemas import Invoice, LineItem


class ExtractionError(Exception):
    """Document could not be turned into a valid Invoice (routed to review)."""


# ---- shared helpers -----------------------------------------------------------------
def _num(raw: Any) -> Decimal:
    s = re.sub(r"[^\d.\-]", "", str(raw))
    try:
        return Decimal(s)
    except InvalidOperation as exc:
        raise ExtractionError(f"not a number: {raw!r}") from exc


def _first(d: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


# ---- mock backend: JSON (simulated OCR key/value output) ----------------------------
def _from_json(text: str) -> Dict[str, Any]:
    try:
        d = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"invalid JSON: {exc}") from exc
    items = _first(d, "line_items", "items") or []
    return {
        "invoice_id": _first(d, "invoice_id", "invoice_number", "invoice_no"),
        "vendor": _first(d, "vendor", "vendor_name", "supplier"),
        "po_number": _first(d, "po_number", "purchase_order", "po"),
        "invoice_date": _first(d, "invoice_date", "date"),
        "currency": _first(d, "currency"),
        "subtotal": _first(d, "subtotal"),
        "tax_rate": _first(d, "tax_rate"),
        "tax_amount": _first(d, "tax_amount", "tax"),
        "total": _first(d, "total", "total_due"),
        "line_items": [
            {
                "sku": _first(i, "sku", "item_code"),
                "description": _first(i, "description", "desc") or "",
                "quantity": _first(i, "quantity", "qty"),
                "unit_price": _first(i, "unit_price", "price"),
                "line_total": _first(i, "line_total", "amount"),
            }
            for i in items
        ],
    }


# ---- mock backend: Markdown / plain text --------------------------------------------
_FIELD = {
    "vendor": re.compile(r"^(?:vendor|supplier|from)\s*:\s*(.+)$", re.I),
    "invoice_id": re.compile(r"^invoice\s*(?:no\.?|number|#|id)\s*:\s*(\S+)", re.I),
    "invoice_date": re.compile(r"^(?:invoice\s*)?date\s*:\s*(\S+)", re.I),
    "po_number": re.compile(r"^(?:po|purchase\s*order)(?:\s*(?:number|no\.?|#))?\s*:\s*(.*)$", re.I),
    "currency": re.compile(r"^currency\s*:\s*(\S+)", re.I),
    "subtotal": re.compile(r"^sub\s*-?total\s*:\s*(.+)$", re.I),
    "total": re.compile(r"^(?:grand\s+)?total(?:\s+due)?\s*:\s*(.+)$", re.I),
}
_TAX = re.compile(r"^tax(?:\s*\(\s*([\d.]+)\s*%\s*\))?\s*:\s*(.+)$", re.I)


def _from_text(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"line_items": []}
    for raw in text.splitlines():
        line = raw.replace("**", "").strip().lstrip("-*# ").strip()
        if not line:
            continue
        if "|" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if (len(cells) == 5 and cells[0].lower() != "sku"
                    and not set(cells[0]) <= set("-: ")
                    and re.search(r"\d", cells[2])):
                out["line_items"].append(dict(zip(
                    ["sku", "description", "quantity", "unit_price", "line_total"], cells)))
            continue
        m = _TAX.match(line)
        if m:
            out["tax_rate"], out["tax_amount"] = m.group(1), m.group(2)
            continue
        for key, rx in _FIELD.items():
            m = rx.match(line)
            if m and key not in out:
                out[key] = m.group(1).strip()
                break
    return out


# ---- live backend -------------------------------------------------------------------
_PROMPT = """You extract data from vendor invoice text (OCR output) into JSON.
Rules: transcribe values exactly as printed; do NOT calculate, correct or infer numbers;
use null for anything not present (e.g. a missing PO number). Output only one JSON object
matching this JSON Schema:

{schema}

Invoice text:
---
{text}
---"""


def _call_llm(prompt: str) -> str:  # isolated so tests can stub it
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ExtractionError("ANTHROPIC_API_KEY not set (use --mock for offline mode)")
    import anthropic  # lazy: not needed in mock mode

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5"),
        max_tokens=2000,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def _from_llm(text: str) -> Dict[str, Any]:
    prompt = _PROMPT.format(schema=json.dumps(Invoice.model_json_schema()), text=text)
    reply = _call_llm(prompt)
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise ExtractionError("LLM reply contained no JSON object")
    try:
        return json.loads(reply[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"LLM returned invalid JSON: {exc}") from exc


# ---- public API ---------------------------------------------------------------------
def extract_invoice(text: str, mock: bool = True) -> Invoice:
    """Extract and strictly validate one invoice. Raises ExtractionError on any failure."""
    if mock:
        raw = _from_json(text) if text.lstrip().startswith("{") else _from_text(text)
    else:
        raw = _from_llm(text)
    try:
        items: List[LineItem] = [
            LineItem(**{k: (_num(v) if k in ("quantity", "unit_price", "line_total") else v)
                        for k, v in i.items()})
            for i in raw.get("line_items", [])
        ]
        return Invoice(
            invoice_id=raw.get("invoice_id"),
            vendor=raw.get("vendor"),
            po_number=raw.get("po_number"),
            invoice_date=raw.get("invoice_date"),
            currency=raw.get("currency"),
            line_items=items,
            subtotal=_num(raw["subtotal"]) if raw.get("subtotal") is not None else None,
            tax_rate=_num(raw["tax_rate"]) if raw.get("tax_rate") not in (None, "") else None,
            tax_amount=_num(raw["tax_amount"]) if raw.get("tax_amount") is not None else None,
            total=_num(raw["total"]) if raw.get("total") is not None else None,
        )
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
        raise ExtractionError(f"schema validation failed: {', '.join(fields)}") from exc
