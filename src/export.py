from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.invoice_schema import InvoiceData
from src.validation import ValidationReport


def invoice_to_json_str(invoice: InvoiceData) -> str:
    """Serialize InvoiceData to pretty JSON string."""
    return invoice.model_dump_json(indent=2)


def invoice_to_summary_df(invoice: InvoiceData) -> pd.DataFrame:
    """Convert top-level invoice fields into a single-row Pandas DataFrame."""
    data = invoice.model_dump(mode="json", exclude={"line_items"})
    data["line_item_count"] = len(invoice.line_items)
    return pd.DataFrame([data])


def invoice_to_csv_str(invoice: InvoiceData) -> str:
    """Serialize top-level invoice summary to CSV string."""
    df = invoice_to_summary_df(invoice)
    return df.to_csv(index=False)


def save_outputs(
    stem: str,
    raw_ocr_markdown: str,
    invoice: InvoiceData,
    validation: ValidationReport,
    outputs_root: str | Path = "outputs",
) -> Dict[str, Path]:
    """Persist raw OCR markdown, extracted JSON, summary CSV, and validation report."""
    root = Path(outputs_root)
    ocr_dir = root / "ocr"
    extracted_dir = root / "extracted"
    reports_dir = root / "reports"
    ocr_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ocr_path = ocr_dir / f"{stem}.md"
    json_path = extracted_dir / f"{stem}.json"
    csv_path = extracted_dir / f"{stem}.csv"
    report_path = reports_dir / f"{stem}_validation.json"

    ocr_path.write_text(raw_ocr_markdown, encoding="utf-8")
    json_path.write_text(invoice_to_json_str(invoice), encoding="utf-8")
    csv_path.write_text(invoice_to_csv_str(invoice), encoding="utf-8")
    report_path.write_text(json.dumps(validation.to_dict(), indent=2), encoding="utf-8")

    return {
        "ocr_path": ocr_path,
        "json_path": json_path,
        "csv_path": csv_path,
        "report_path": report_path,
    }
