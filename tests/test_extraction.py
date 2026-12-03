from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

from src.extraction import detect_llm_backend, extract_invoice_data
from src.invoice_schema import InvoiceData, LineItem


def test_detect_llm_backend_uses_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:9999/v1")
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    cfg = detect_llm_backend()
    assert cfg.base_url == "http://localhost:9999/v1"
    assert cfg.model == "custom-model"
    assert cfg.api_key == "test-key"


def test_extract_invoice_data_calls_instructor():
    expected = InvoiceData(
        vendor_name="Acme Corp",
        invoice_number="INV-100",
        invoice_date=date(2026, 1, 10),
        currency="INR",
        subtotal=Decimal("1000.00"),
        total_tax=Decimal("180.00"),
        grand_total=Decimal("1180.00"),
        line_items=[LineItem(description="Service", quantity=Decimal("1"), amount=Decimal("1000.00"))],
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = expected

    with patch("src.extraction.OpenAI"), patch("src.extraction.instructor.from_openai", return_value=mock_client):
        result = extract_invoice_data(
            "Vendor: Acme Corp\nInvoice: INV-100\nGrand Total: 1180.00",
            base_url="http://localhost:1234/v1",
            model="qwen3.8-27b",
        )

    assert result.vendor_name == "Acme Corp"
    assert result.grand_total == Decimal("1180.00")
    mock_client.chat.completions.create.assert_called_once()
