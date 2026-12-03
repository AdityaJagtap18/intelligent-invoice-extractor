from datetime import date
from decimal import Decimal

from src.invoice_schema import InvoiceData, LineItem
from src.validation import is_valid_gstin, validate_invoice


def test_gstin_validation():
    assert is_valid_gstin("27AABCU9603R1ZM") is True
    assert is_valid_gstin("29ABCDE1234F1Z5") is True
    assert is_valid_gstin("INVALIDGSTIN") is False
    assert is_valid_gstin("27AABCU9603R1Z") is False


def test_valid_reconciled_invoice():
    inv = InvoiceData(
        vendor_name="Zenith Solutions",
        vendor_address="Pune, MH",
        vendor_gstin="27AABCU9603R1ZM",
        invoice_number="ZS-2026-101",
        invoice_date=date(2026, 3, 1),
        due_date=date(2026, 3, 31),
        customer_name="Bharat Corp",
        currency="INR",
        subtotal=Decimal("10000.00"),
        discount=Decimal("500.00"),
        cgst=Decimal("855.00"),
        sgst=Decimal("855.00"),
        total_tax=Decimal("1710.00"),
        grand_total=Decimal("11210.00"),
        payment_terms="Net 30",
        line_items=[
            LineItem(
                description="Consulting",
                quantity=Decimal("10"),
                unit_price=Decimal("1000.00"),
                tax_rate=Decimal("18"),
                amount=Decimal("10000.00"),
            )
        ],
    )
    report = validate_invoice(inv)
    assert report.schema_valid is True
    assert report.business_valid is True
    assert report.business_failures == []
    assert report.reconciliation["reconciled"] is True


def test_business_failures_detected_without_mutation():
    inv = InvoiceData(
        vendor_name="Broken Calc Co",
        vendor_gstin="BADGSTIN",
        invoice_number="BC-1",
        invoice_date=date(2026, 5, 10),
        due_date=date(2026, 5, 1),  # precedes invoice_date
        currency="XYZ",  # unknown
        subtotal=Decimal("1000.00"),
        total_tax=Decimal("180.00"),
        grand_total=Decimal("1500.00"),  # mismatch
        line_items=[
            LineItem(description="Item A", amount=Decimal("800.00")),  # != subtotal
        ],
    )
    report = validate_invoice(inv)
    assert report.schema_valid is True
    assert report.business_valid is False
    assert len(report.business_failures) >= 4
    # Ensure original values were not mutated
    assert inv.grand_total == Decimal("1500.00")
    assert inv.subtotal == Decimal("1000.00")
