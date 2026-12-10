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


class LLMAuthError(Exception):
    """The provider rejected the API key (revoked, invalid or forbidden). Every document would fail
    the same way, so this is deliberately NOT an ExtractionError: the run aborts instead."""


# ---- shared helpers -----------------------------------------------------------------
_NOISE = re.compile(r"\s|%|[$€£¥]|USD|EUR|GBP", re.I)  # whitespace, units, currency
_PLAIN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_GROUPED = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")  # 1,200 / 1,200,000.75
_DOTTED_THOUSANDS = re.compile(r"-?\d{1,3}\.\d{3}")       # 1.200 / 0.125: thousands or 3 decimals?


def _normalize_numeric_string(s: str) -> str:
    """English number format only: '.' is the decimal point and ',' may only group thousands in
    blocks of three (1,200.50). Anything else, such as '2,50' or '1,2345' or '1.200,50', is rejected
    instead of guessed."""
    if "," in s:
        if not _GROUPED.fullmatch(s):
            raise ExtractionError(f"comma is not a thousands separator: {s!r}")
        s = s.replace(",", "")
    elif _DOTTED_THOUSANDS.fullmatch(s):
        # '1.200' may mean 1200 in a vendor's dotted format; English reads it as 1.2. Don't guess.
        raise ExtractionError(f"dotted amount needs review (thousands or decimals?): {s!r}")
    if not _PLAIN_NUMBER.fullmatch(s):
        raise ExtractionError(f"not a number: {s!r}")
    return s


def _num(raw: Any) -> Decimal:
    """Parse a monetary/quantity value. Only str, int, float and Decimal are accepted; dicts,
    lists, bools and None are rejected instead of being stringified into a number."""
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float, Decimal)):
        raise ExtractionError(f"not a number: {type(raw).__name__}")
    if isinstance(raw, str):
        return Decimal(_normalize_numeric_string(_NOISE.sub("", raw)))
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
        d = json.loads(text, parse_float=str)  # keep numeric literals as text so 1.200 hits the same rule as "1.200"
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


def _call_gemini(prompt: str) -> str:
    """One Gemini call (google-genai, Interactions API, same request shape as DealDesk).
    Any failure becomes ExtractionError; a failed live call is never replaced by mock output.
    The API key is removed from every error message."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip()
    if not key:
        raise ExtractionError("GEMINI_API_KEY not set (use --mock for offline mode)")
    if not model:
        raise ExtractionError("GEMINI_MODEL not set (see .env.example)")
    try:
        from google import genai  # lazy: only needed for PIPELINE_LLM_PROVIDER=gemini
    except ImportError as exc:
        raise ExtractionError("google-genai is not installed (pip install google-genai, Python >= 3.11)") from exc
    try:
        client = genai.Client(api_key=key)
        result = client.interactions.create(
            model=model,
            input=prompt,
            response_format={"type": "text", "mime_type": "application/json",
                             "schema": Invoice.model_json_schema()},
            timeout=90.0,
        )
    except Exception as exc:  # noqa: BLE001 - SDK/network errors: surface, never fall back to mock
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "")
        if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
            raise LLMAuthError(f"Gemini rejected the API key ({code} {status}); run aborted") from None
        raise ExtractionError(f"Gemini call failed: {type(exc).__name__}: "
                              f"{str(exc).replace(key, '***')}") from None
    status = str(getattr(result, "status", "") or "")
    if status != "completed":
        raise ExtractionError(f"Gemini interaction status {status or 'unknown'}")
    text = getattr(result, "output_text", None)
    if not text:
        raise ExtractionError("Gemini returned empty output")
    return text


def _call_llm(prompt: str) -> str:  # isolated so tests can stub it
    """One API call, to the provider named by PIPELINE_LLM_PROVIDER (default: anthropic).
    Any API/network failure becomes ExtractionError so one bad document is routed to review
    instead of aborting the whole batch."""
    provider = os.environ.get("PIPELINE_LLM_PROVIDER", "anthropic").strip().lower()
    if provider == "gemini":
        return _call_gemini(prompt)
    if provider != "anthropic":
        raise ExtractionError(f"unknown PIPELINE_LLM_PROVIDER {provider!r} (use anthropic or gemini)")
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
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
        # A revoked or forbidden key affects every document: abort the run, don't route each to review.
        raise LLMAuthError(f"Anthropic rejected the API key ({type(exc).__name__}); run aborted") from None
    except Exception as exc:  # noqa: BLE001 - deliberate: isolate per-document failures
        raise ExtractionError(f"LLM call failed: {type(exc).__name__}: {exc}") from exc


def _from_llm(text: str) -> Dict[str, Any]:
    prompt = _PROMPT.format(schema=json.dumps(Invoice.model_json_schema()), text=text)
    reply = _call_llm(prompt)
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise ExtractionError("LLM reply contained no JSON object")
    try:
        return json.loads(reply[start:end + 1], parse_float=str)  # same rule as mock JSON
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
    except (TypeError, AttributeError, KeyError) as exc:  # wrong-shaped values inside valid JSON
        raise ExtractionError(f"unexpected structure: {type(exc).__name__}: {exc}") from exc
