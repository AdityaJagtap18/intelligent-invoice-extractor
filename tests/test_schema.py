from datetime import date
from decimal import Decimal
import pytest
from pydantic import ValidationError

from src.invoice_schema import InvoiceData, LineItem


def test_valid_invoice_schema():
    inv = InvoiceData(
        vendor_name="Acme Tech Pvt Ltd",
        vendor_gstin="27AABCU9603R1ZM",
        invoice_number="INV-2026-001",
        invoice_date="2026-01-15",
        due_date="15/02/2026",
        currency="₹",
        subtotal="10,000.00",
        cgst="900.00",
        sgst="900.00",
        total_tax="1,800.00",
        grand_total="INR 11,800.00",
        line_items=[
            LineItem(
                description="Cloud Hosting",
                quantity="2",
                unit_price="5,000.00",
                tax_rate="18%",
                amount="10,000.00",
            )
        ],
    )
    assert inv.currency == "INR"
    assert inv.invoice_date == date(2026, 1, 15)
    assert inv.due_date == date(2026, 2, 15)
    assert inv.subtotal == Decimal("10000.00")
    assert inv.grand_total == Decimal("11800.00")
    assert inv.line_items[0].tax_rate == Decimal("18")


def test_null_and_missing_optional_fields():
    inv = InvoiceData(
        vendor_name="Local Traders",
        invoice_number="LT-01",
        vendor_gstin="null",
        due_date="N/A",
        discount="",
    )
    assert inv.vendor_gstin is None
    assert inv.due_date is None
    assert inv.discount is None
    assert inv.line_items == []


def test_invalid_date_raises_validation_error():
    with pytest.raises(ValidationError):
        InvoiceData(invoice_date="not-a-date")
