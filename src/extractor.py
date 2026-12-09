"""Structured extraction: unstructured document text -> validated `Invoice`.

Two interchangeable backends behind one function:
  * mock=True  : deterministic rule-based parser, offline, zero cost (CI / demos).
  * mock=False : Anthropic API. The model only *transcribes* fields; every number is
                 re-validated by Pydantic and all math is done later by the rules engine.
"""
from __future__ import annotations

import csv
import json
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from .schemas import Invoice, LineItem


class ExtractionError(Exception):
    """Document could not be turned into a valid Invoice (routed to review)."""


# ---- shared helpers -----------------------------------------------------------------
_NOISE = re.compile(r"\s|%|[$€£¥]|USD|EUR|GBP", re.I)  # whitespace, units, currency (not separators)
_PLAIN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_GROUPED_COMMA = re.compile(r"-?\d{1,3}(?:,\d{3})+")       # en thousands: 1,200 / 1,200,000
_GROUPED_DOT = re.compile(r"-?\d{1,3}(?:\.\d{3})+")        # de thousands: 1.200 / 1.200.000
_DECIMAL_COMMA = re.compile(r"-?\d+,\d{1,2}")              # de decimal: 2,5 / 1200,50
_SINGLE_SEP_3DIGITS = re.compile(r"-?\d+[.,]\d{3}")        # 1.200 / 1,200: meaning depends on locale
_DE_NUMBER = re.compile(r"-?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?")
_EN_INT_GROUPS = re.compile(r"-?\d{1,3}(?:,\d{3})*")

VENDOR_LOCALES_PATH = Path(__file__).resolve().parent.parent / "data" / "vendor_locales.csv"
_LOCALES = {"en", "de"}


def _vendor_locale(vendor: Any) -> Optional[str]:
    """Number format ('en' or 'de') configured for a vendor, or None if the vendor is not listed."""
    if not isinstance(vendor, str) or not VENDOR_LOCALES_PATH.exists():
        return None
    key = vendor.strip().lower()
    with VENDOR_LOCALES_PATH.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["vendor"].strip().lower() == key:
                fmt = row["number_format"].strip().lower()
                if fmt not in _LOCALES:
                    raise ValueError(f"vendor_locales.csv: unknown number_format {fmt!r} for {vendor!r}")
                return fmt
    return None


def _normalize_numeric_string(s: str, locale: Optional[str] = None) -> str:
    """Turn a cleaned string into a plain '-?digits[.digits]' form, or raise ExtractionError.

    locale='en': '.' is the decimal point; ',' may only group thousands (1,200.50).
    locale='de': ',' is the decimal comma; '.' may only group thousands (1.200,50).
    locale=None (vendor unknown): only unambiguous forms are accepted. A single separator followed
    by exactly three digits (1.200, 1,200) could mean either thousands or decimals, so it is rejected."""
    if locale == "en":
        if "," in s and not _EN_INT_GROUPS.fullmatch(s.split(".")[0]):
            raise ExtractionError(f"comma is not a thousands separator for en format: {s!r}")
        s = s.replace(",", "")
    elif locale == "de":
        if not _DE_NUMBER.fullmatch(s):
            raise ExtractionError(f"not a de-format number: {s!r}")
        s = s.replace(".", "").replace(",", ".")
    else:
        if _SINGLE_SEP_3DIGITS.fullmatch(s):
            raise ExtractionError(f"ambiguous: {s!r} (vendor number format unknown)")
        if "," in s and "." in s:
            # Both present: the one that appears last is the decimal point, the other is grouping.
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
        elif "," in s:
            if _DECIMAL_COMMA.fullmatch(s):
                s = s.replace(",", ".")
            else:
                raise ExtractionError(f"ambiguous separators: {s!r}")
        elif s.count(".") > 1:
            if not _GROUPED_DOT.fullmatch(s):
                raise ExtractionError(f"ambiguous separators: {s!r}")
            s = s.replace(".", "")  # de thousands: 1.200.000
    if not _PLAIN_NUMBER.fullmatch(s):
        raise ExtractionError(f"not a number: {s!r}")
    return s


def _num(raw: Any, locale: Optional[str] = None) -> Decimal:
    """Parse a monetary/quantity value. Only str, int, float and Decimal are accepted; dicts,
    lists, bools and None are rejected instead of being stringified into a number."""
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float, Decimal)):
        raise ExtractionError(f"not a number: {type(raw).__name__}")
    if isinstance(raw, str):
        return Decimal(_normalize_numeric_string(_NOISE.sub("", raw), locale))
    try:
        value = Decimal(str(raw))
    except InvalidOperation as exc:
        raise ExtractionError(f"not a number: {raw!r}") from exc
    if not value.is_finite():
        raise ExtractionError(f"not a finite number: {raw!r}")
    return value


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
    if not isinstance(d, dict):
        raise ExtractionError("JSON document is not an object")
    items = _first(d, "line_items", "items") or []
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ExtractionError("line_items must be a list of objects")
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
    """One API call. Any API/network failure becomes ExtractionError so one bad document
    is routed to review instead of aborting the whole batch."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ExtractionError("ANTHROPIC_API_KEY not set (use --mock for offline mode)")
    import anthropic  # lazy: not needed in mock mode

    try:
        client = anthropic.Anthropic(timeout=60.0, max_retries=2)
        kwargs = dict(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5"),
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        try:
            msg = client.messages.create(temperature=0, **kwargs)
        except anthropic.BadRequestError as exc:
            if "temperature" not in str(exc).lower():
                raise
            msg = client.messages.create(**kwargs)  # model rejects the parameter: retry without it
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    except ExtractionError:
        raise
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
        # A revoked or forbidden key affects every document: abort the run, don't route each to review.
        raise
    except Exception as exc:  # noqa: BLE001 - deliberate: isolate per-document failures
        raise ExtractionError(f"LLM call failed: {type(exc).__name__}: {exc}") from exc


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
    if not isinstance(raw, dict):
        raise ExtractionError("extraction result is not a JSON object")
    raw_items = raw.get("line_items")
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list) or not all(isinstance(i, dict) for i in raw_items):
        raise ExtractionError("line_items must be a list of objects")
    raw = {**raw, "line_items": raw_items}
    locale = _vendor_locale(raw.get("vendor"))
    try:
        items: List[LineItem] = [
            LineItem(**{k: (_num(v, locale) if k in ("quantity", "unit_price", "line_total") else v)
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
            subtotal=_num(raw["subtotal"], locale) if raw.get("subtotal") is not None else None,
            tax_rate=_num(raw["tax_rate"], locale) if raw.get("tax_rate") not in (None, "") else None,
            tax_amount=_num(raw["tax_amount"], locale) if raw.get("tax_amount") is not None else None,
            total=_num(raw["total"], locale) if raw.get("total") is not None else None,
        )
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
        raise ExtractionError(f"schema validation failed: {', '.join(fields)}") from exc
    except (TypeError, AttributeError, KeyError) as exc:  # wrong-shaped values inside valid JSON
        raise ExtractionError(f"unexpected structure: {type(exc).__name__}: {exc}") from exc
