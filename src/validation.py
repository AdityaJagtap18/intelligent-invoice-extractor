from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from src.invoice_schema import InvoiceData

GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
SUPPORTED_CURRENCIES = {"INR", "USD", "EUR", "GBP", "AED", "SGD", "JPY", "AUD", "CAD"}

CORE_EXPECTED_FIELDS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "currency",
    "subtotal",
    "grand_total",
]

OPTIONAL_IMPORTANT_FIELDS = [
    "vendor_address",
    "vendor_gstin",
    "due_date",
    "customer_name",
    "total_tax",
    "payment_terms",
]


@dataclass
class ValidationReport:
    """Structured validation outcome separating schema, business, missing, and warnings."""

    schema_valid: bool
    business_valid: bool
    schema_errors: List[str] = field(default_factory=list)
    business_failures: List[str] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    reconciliation: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_valid": self.schema_valid,
            "business_valid": self.business_valid,
            "schema_errors": self.schema_errors,
            "business_failures": self.business_failures,
            "missing_fields": self.missing_fields,
            "warnings": self.warnings,
            "reconciliation": self.reconciliation,
        }


def is_valid_gstin(gstin: str) -> bool:
    """Check Indian 15-character GSTIN format."""
    return bool(GSTIN_REGEX.match(gstin.strip().upper()))


def validate_invoice(
    invoice_or_raw: InvoiceData | Dict[str, Any],
    tolerance: Decimal = Decimal("1.00"),
) -> ValidationReport:
    """Validate an invoice against Pydantic schema and business rules without mutating values."""
    schema_errors: List[str] = []
    business_failures: List[str] = []
    missing_fields: List[str] = []
    warnings: List[str] = []
    reconciliation: Dict[str, Any] = {}

    if isinstance(invoice_or_raw, InvoiceData):
        invoice = invoice_or_raw
        schema_valid = True
    else:
        try:
            invoice = InvoiceData.model_validate(invoice_or_raw)
            schema_valid = True
        except ValidationError as exc:
            schema_valid = False
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"])
                schema_errors.append(f"{loc}: {err['msg']}")
            return ValidationReport(
                schema_valid=False,
                business_valid=False,
                schema_errors=schema_errors,
            )

    # Track missing fields
    for field_name in CORE_EXPECTED_FIELDS:
        if getattr(invoice, field_name) is None:
            missing_fields.append(field_name)
            warnings.append(f"Missing core field: {field_name}")

    for field_name in OPTIONAL_IMPORTANT_FIELDS:
        if getattr(invoice, field_name) is None:
            missing_fields.append(field_name)

    if not invoice.line_items:
        missing_fields.append("line_items")
        warnings.append("No line items were extracted.")

    # Rule 2 & 3: Date validity and due_date >= invoice_date
    if invoice.invoice_date is not None:
        if invoice.invoice_date < date(1990, 1, 1) or invoice.invoice_date > date(2100, 12, 31):
            business_failures.append(
                f"Invoice date {invoice.invoice_date.isoformat()} is outside reasonable range."
            )
    if invoice.invoice_date is not None and invoice.due_date is not None:
        if invoice.due_date < invoice.invoice_date:
            business_failures.append(
                f"Due date ({invoice.due_date.isoformat()}) precedes invoice date ({invoice.invoice_date.isoformat()})."
            )

    # Rule 4: Non-negative monetary values
    for field_name in ("subtotal", "discount", "cgst", "sgst", "igst", "total_tax", "grand_total"):
        val = getattr(invoice, field_name)
        if val is not None and val < Decimal("0"):
            business_failures.append(f"Monetary field '{field_name}' is negative ({val}).")

    for idx, item in enumerate(invoice.line_items, start=1):
        for attr in ("quantity", "unit_price", "tax_rate", "amount"):
            val = getattr(item, attr)
            if val is not None and val < Decimal("0"):
                business_failures.append(f"Line item #{idx} '{attr}' is negative ({val}).")

    # Rule 5: Currency recognition
    if invoice.currency is not None and invoice.currency.upper() not in SUPPORTED_CURRENCIES:
        business_failures.append(f"Unrecognized currency code: {invoice.currency!r}.")

    # Rule 6: GSTIN format check when supplied
    if invoice.vendor_gstin is not None and not is_valid_gstin(invoice.vendor_gstin):
        business_failures.append(
            f"Vendor GSTIN '{invoice.vendor_gstin}' does not match standard 15-character GSTIN format."
        )
    if invoice.customer_gstin is not None and not is_valid_gstin(invoice.customer_gstin):
        business_failures.append(
            f"Customer GSTIN '{invoice.customer_gstin}' does not match standard 15-character GSTIN format."
        )

    # Tax component consistency check (cgst + sgst + igst vs total_tax)
    tax_parts = [t for t in (invoice.cgst, invoice.sgst, invoice.igst) if t is not None]
    computed_tax_from_parts: Optional[Decimal] = sum(tax_parts, Decimal("0")) if tax_parts else None
    if computed_tax_from_parts is not None and invoice.total_tax is not None:
        tax_diff = abs(computed_tax_from_parts - invoice.total_tax)
        if tax_diff > tolerance:
            warnings.append(
                f"Sum of CGST+SGST+IGST ({computed_tax_from_parts}) differs from stated total_tax ({invoice.total_tax}) by {tax_diff}."
            )

    effective_tax = (
        invoice.total_tax
        if invoice.total_tax is not None
        else (computed_tax_from_parts if computed_tax_from_parts is not None else Decimal("0"))
    )

    # Rule 7: Line-item totals compared with stated subtotal
    item_amounts = [item.amount for item in invoice.line_items if item.amount is not None]
    if item_amounts and invoice.subtotal is not None:
        line_items_sum = sum(item_amounts, Decimal("0"))
        subtotal_diff = abs(line_items_sum - invoice.subtotal)
        reconciliation["line_items_sum"] = str(line_items_sum)
        reconciliation["stated_subtotal"] = str(invoice.subtotal)
        reconciliation["line_items_vs_subtotal_diff"] = str(subtotal_diff)
        if subtotal_diff > tolerance:
            business_failures.append(
                f"Line items sum ({line_items_sum}) does not reconcile with stated subtotal ({invoice.subtotal}); difference = {subtotal_diff}."
            )

    # Check individual line item qty * unit_price vs amount
    for idx, item in enumerate(invoice.line_items, start=1):
        if item.quantity is not None and item.unit_price is not None and item.amount is not None:
            expected_amt = item.quantity * item.unit_price
            diff = abs(expected_amt - item.amount)
            if diff > tolerance:
                warnings.append(
                    f"Line item #{idx} ({item.description}): qty*unit_price ({expected_amt}) != amount ({item.amount})."
                )

    # Rule 1: Subtotal - discount + tax == grand_total
    if invoice.subtotal is not None and invoice.grand_total is not None:
        discount = invoice.discount or Decimal("0")
        expected_grand = invoice.subtotal - discount + effective_tax
        grand_diff = abs(expected_grand - invoice.grand_total)
        reconciliation["expected_grand_total"] = str(expected_grand)
        reconciliation["stated_grand_total"] = str(invoice.grand_total)
        reconciliation["grand_total_diff"] = str(grand_diff)
        reconciliation["reconciled"] = grand_diff <= tolerance
        if grand_diff > tolerance:
            business_failures.append(
                f"Total mismatch: subtotal ({invoice.subtotal}) - discount ({discount}) + tax ({effective_tax}) = {expected_grand}, "
                f"but grand_total is {invoice.grand_total} (diff = {grand_diff})."
            )
    else:
        reconciliation["reconciled"] = None

    business_valid = len(business_failures) == 0
    return ValidationReport(
        schema_valid=schema_valid,
        business_valid=business_valid,
        schema_errors=schema_errors,
        business_failures=business_failures,
        missing_fields=missing_fields,
        warnings=warnings,
        reconciliation=reconciliation,
    )
