from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator


_EMPTY_STRINGS = {"", "none", "null", "n/a", "na", "-", "--"}


def _clean_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in _EMPTY_STRINGS:
        return None
    return text


def _parse_decimal(value: Any) -> Optional[Decimal]:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    text = str(value).strip()
    if text.lower() in _EMPTY_STRINGS:
        return None
    # Strip common currency prefixes/symbols and thousands separators
    cleaned = re.sub(r"[₹$,\s]", "", text)
    cleaned = re.sub(r"^(INR|Rs\.?|USD|EUR|GBP)\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip("%")
    if cleaned.lower() in _EMPTY_STRINGS:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal value: {value!r}") from exc


def _parse_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if text.lower() in _EMPTY_STRINGS:
        return None
    for fmt in (
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%d-%b-%Y",
        "%d %b %Y",
        "%d-%B-%Y",
        "%d %B %Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format: {value!r}")


class LineItem(BaseModel):
    """Structured representation of a single invoice line item."""

    description: str = Field(..., description="Item or service description.")
    quantity: Optional[Decimal] = Field(default=None, description="Quantity billed.")
    unit_price: Optional[Decimal] = Field(default=None, description="Price per unit.")
    tax_rate: Optional[Decimal] = Field(
        default=None, description="Applicable tax percentage (e.g., 18 for 18%)."
    )
    amount: Optional[Decimal] = Field(default=None, description="Line item total amount.")

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, v: Any) -> str:
        cleaned = _clean_optional_str(v)
        if not cleaned:
            raise ValueError("Line item description cannot be empty.")
        return cleaned

    @field_validator("quantity", "unit_price", "tax_rate", "amount", mode="before")
    @classmethod
    def _validate_decimals(cls, v: Any) -> Optional[Decimal]:
        return _parse_decimal(v)


class InvoiceData(BaseModel):
    """Structured invoice schema extracted from OCR markdown/text."""

    vendor_name: Optional[str] = Field(default=None, description="Name of the issuing vendor.")
    vendor_address: Optional[str] = Field(default=None, description="Vendor billing address.")
    vendor_gstin: Optional[str] = Field(default=None, description="15-char Indian GSTIN of vendor.")
    invoice_number: Optional[str] = Field(default=None, description="Unique invoice identifier.")
    invoice_date: Optional[date] = Field(default=None, description="Date invoice was issued.")
    due_date: Optional[date] = Field(default=None, description="Payment due date.")
    customer_name: Optional[str] = Field(default=None, description="Billed customer/company name.")
    customer_gstin: Optional[str] = Field(default=None, description="Customer GSTIN if present.")
    currency: Optional[str] = Field(default=None, description="3-letter ISO currency code, e.g. INR.")
    subtotal: Optional[Decimal] = Field(default=None, description="Pre-tax subtotal.")
    discount: Optional[Decimal] = Field(default=None, description="Discount amount if applied.")
    cgst: Optional[Decimal] = Field(default=None, description="Central GST amount.")
    sgst: Optional[Decimal] = Field(default=None, description="State GST amount.")
    igst: Optional[Decimal] = Field(default=None, description="Integrated GST amount.")
    total_tax: Optional[Decimal] = Field(default=None, description="Total tax amount.")
    grand_total: Optional[Decimal] = Field(default=None, description="Final payable total.")
    payment_terms: Optional[str] = Field(default=None, description="Payment terms text.")
    line_items: List[LineItem] = Field(default_factory=list, description="Extracted line items.")

    @field_validator(
        "vendor_name",
        "vendor_address",
        "invoice_number",
        "customer_name",
        "payment_terms",
        mode="before",
    )
    @classmethod
    def _validate_strings(cls, v: Any) -> Optional[str]:
        return _clean_optional_str(v)

    @field_validator("vendor_gstin", "customer_gstin", mode="before")
    @classmethod
    def _validate_gstin_str(cls, v: Any) -> Optional[str]:
        cleaned = _clean_optional_str(v)
        return cleaned.upper().replace(" ", "") if cleaned else None

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, v: Any) -> Optional[str]:
        cleaned = _clean_optional_str(v)
        if not cleaned:
            return None
        mapping = {"₹": "INR", "RS": "INR", "RS.": "INR", "RUPEES": "INR", "$": "USD", "€": "EUR"}
        upper = cleaned.upper()
        return mapping.get(upper, upper)

    @field_validator("invoice_date", "due_date", mode="before")
    @classmethod
    def _validate_dates(cls, v: Any) -> Optional[date]:
        return _parse_date(v)

    @field_validator(
        "subtotal",
        "discount",
        "cgst",
        "sgst",
        "igst",
        "total_tax",
        "grand_total",
        mode="before",
    )
    @classmethod
    def _validate_money(cls, v: Any) -> Optional[Decimal]:
        return _parse_decimal(v)
