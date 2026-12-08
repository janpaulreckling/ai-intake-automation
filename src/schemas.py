"""Pydantic schemas: the strict contract between extraction and the rules engine."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

_EMPTY_PO = {"", "n/a", "na", "none", "null", "-", "tbd"}


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str = Field(min_length=1)
    description: str = ""
    quantity: Decimal = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    line_total: Decimal = Field(ge=0)

    @field_validator("sku")
    @classmethod
    def _norm_sku(cls, v: str) -> str:
        return v.strip().upper()


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_id: str = Field(min_length=1)
    vendor: str = Field(min_length=1)
    po_number: Optional[str] = None
    invoice_date: date
    currency: str = Field(min_length=3, max_length=3)
    line_items: List[LineItem] = Field(min_length=1)
    subtotal: Decimal = Field(ge=0)
    tax_rate: Optional[Decimal] = Field(default=None, ge=0, le=100)  # percent, e.g. 8.0
    tax_amount: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)

    @field_validator("invoice_id", "vendor")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @field_validator("po_number", mode="before")
    @classmethod
    def _norm_po(cls, v):
        if v is None:
            return None
        v = str(v).strip()
        return None if v.lower() in _EMPTY_PO else v.upper()

    @field_validator("currency")
    @classmethod
    def _norm_ccy(cls, v: str) -> str:
        return v.strip().upper()
