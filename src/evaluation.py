from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.invoice_schema import InvoiceData

EVALUATED_FIELDS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "vendor_gstin",
    "subtotal",
    "total_tax",
    "grand_total",
    "currency",
]

MONETARY_FIELDS = {"subtotal", "total_tax", "grand_total"}


@dataclass
class FieldComparison:
    field_name: str
    expected: Any
    extracted: Any
    status: str  # "correct", "incorrect", "missing"


@dataclass
class InvoiceEvalResult:
    invoice_id: str
    total_fields: int
    correct_fields: int
    incorrect_fields: int
    missing_fields: int
    accuracy: float
    comparisons: List[FieldComparison] = field(default_factory=list)


def _norm_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val).strip()).upper()
    return s if s else None


def _to_decimal(val: Any) -> Optional[Decimal]:
    if val is None:
        return None
    if isinstance(val, Decimal):
        return val
    try:
        return Decimal(str(val))
    except InvalidOperation:
        return None


def _to_date_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, date):
        return val.isoformat()
    return str(val).strip()


def compare_field(
    field_name: str,
    expected: Any,
    extracted: Any,
    monetary_tolerance: Decimal = Decimal("0.05"),
) -> str:
    """Return 'correct', 'incorrect', or 'missing' for a single field."""
    # If ground truth is None and extracted is None -> correct
    if expected is None and extracted is None:
        return "correct"
    # If ground truth expects a value but extracted is None -> missing
    if expected is not None and extracted is None:
        return "missing"
    # If ground truth is None but extracted has a value -> incorrect (hallucinated)
    if expected is None and extracted is not None:
        return "incorrect"

    if field_name in MONETARY_FIELDS:
        exp_d = _to_decimal(expected)
        ext_d = _to_decimal(extracted)
        if exp_d is None or ext_d is None:
            return "incorrect"
        return "correct" if abs(exp_d - ext_d) <= monetary_tolerance else "incorrect"

    if field_name == "invoice_date":
        return "correct" if _to_date_str(expected) == _to_date_str(extracted) else "incorrect"

    return "correct" if _norm_str(expected) == _norm_str(extracted) else "incorrect"


def evaluate_single_invoice(
    invoice_id: str,
    extracted: InvoiceData | Dict[str, Any],
    ground_truth: Dict[str, Any],
    monetary_tolerance: Decimal = Decimal("0.05"),
) -> InvoiceEvalResult:
    """Evaluate extracted invoice fields against a ground-truth dictionary."""
    ext_dict = (
        extracted.model_dump(mode="json")
        if isinstance(extracted, InvoiceData)
        else extracted
    )
    comparisons: List[FieldComparison] = []
    correct = 0
    incorrect = 0
    missing = 0

    for fname in EVALUATED_FIELDS:
        exp_val = ground_truth.get(fname)
        ext_val = ext_dict.get(fname)
        status = compare_field(fname, exp_val, ext_val, monetary_tolerance=monetary_tolerance)
        comparisons.append(
            FieldComparison(
                field_name=fname,
                expected=exp_val,
                extracted=ext_val,
                status=status,
            )
        )
        if status == "correct":
            correct += 1
        elif status == "missing":
            missing += 1
        else:
            incorrect += 1

    total = len(EVALUATED_FIELDS)
    return InvoiceEvalResult(
        invoice_id=invoice_id,
        total_fields=total,
        correct_fields=correct,
        incorrect_fields=incorrect,
        missing_fields=missing,
        accuracy=(correct / total) if total else 0.0,
        comparisons=comparisons,
    )


def evaluate_batch(
    results_by_id: Dict[str, InvoiceData | Dict[str, Any]],
    ground_truth_path: str | Path,
    monetary_tolerance: Decimal = Decimal("0.05"),
) -> Dict[str, Any]:
    """Evaluate a batch of extracted invoices against ground_truth.json."""
    gt_data = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    per_invoice: List[Dict[str, Any]] = []
    field_totals: Dict[str, Dict[str, int]] = {
        fname: {"total": 0, "correct": 0, "incorrect": 0, "missing": 0}
        for fname in EVALUATED_FIELDS
    }

    total_fields = 0
    total_correct = 0
    total_incorrect = 0
    total_missing = 0

    for inv_id, extracted in results_by_id.items():
        if inv_id not in gt_data:
            continue
        res = evaluate_single_invoice(
            inv_id, extracted, gt_data[inv_id], monetary_tolerance=monetary_tolerance
        )
        total_fields += res.total_fields
        total_correct += res.correct_fields
        total_incorrect += res.incorrect_fields
        total_missing += res.missing_fields

        for comp in res.comparisons:
            ft = field_totals[comp.field_name]
            ft["total"] += 1
            ft[comp.status] += 1

        per_invoice.append(
            {
                "invoice_id": res.invoice_id,
                "total_fields": res.total_fields,
                "correct_fields": res.correct_fields,
                "incorrect_fields": res.incorrect_fields,
                "missing_fields": res.missing_fields,
                "accuracy": round(res.accuracy * 100, 2),
                "comparisons": [
                    {
                        "field": c.field_name,
                        "expected": c.expected,
                        "extracted": c.extracted,
                        "status": c.status,
                    }
                    for c in res.comparisons
                ],
            }
        )

    field_accuracy = {
        fname: {
            **counts,
            "accuracy_pct": round((counts["correct"] / counts["total"]) * 100, 2)
            if counts["total"]
            else 0.0,
        }
        for fname, counts in field_totals.items()
    }

    return {
        "monetary_tolerance": str(monetary_tolerance),
        "invoices_evaluated": len(per_invoice),
        "total_fields_evaluated": total_fields,
        "correct_fields": total_correct,
        "incorrect_fields": total_incorrect,
        "missing_fields": total_missing,
        "overall_accuracy_pct": round((total_correct / total_fields) * 100, 2)
        if total_fields
        else 0.0,
        "field_level_accuracy": field_accuracy,
        "per_invoice": per_invoice,
    }


def save_evaluation_report(report: Dict[str, Any], output_path: str | Path) -> Path:
    """Save batch evaluation report JSON to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
