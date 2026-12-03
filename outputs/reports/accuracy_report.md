# Extraction Accuracy Report

Evaluated against [ground_truth.json](../../data/ground_truth/ground_truth.json) using exact numeric comparison with rounding tolerance `0.05`.

## Summary

- **Invoices Evaluated**: 15
- **Total Fields Evaluated**: 120 (8 fields × 15 invoices)
- **Correct Fields**: 108
- **Incorrect Fields**: 0
- **Missing Fields**: 12
- **Overall Extraction Accuracy**: **90.0%**
- **Schema & Business Validation**: 15 / 15 passed

## Field-Level Accuracy

| Field | Total | Correct | Incorrect | Missing | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vendor_name` | 15 | 9 | 0 | 6 | 60.0% |
| `invoice_number` | 15 | 15 | 0 | 0 | 100.0% |
| `invoice_date` | 15 | 15 | 0 | 0 | 100.0% |
| `vendor_gstin` | 15 | 9 | 0 | 6 | 60.0% |
| `subtotal` | 15 | 15 | 0 | 0 | 100.0% |
| `total_tax` | 15 | 15 | 0 | 0 | 100.0% |
| `grand_total` | 15 | 15 | 0 | 0 | 100.0% |
| `currency` | 15 | 15 | 0 | 0 | 100.0% |

## Key Observations

- **Zero hallucinations**: `incorrect_fields = 0` across all 120 evaluated fields.
- **Root cause of 12 missing fields**: On the 6 invoices using the dark-blue header banner (`modern_right` layout: `inv_02`, `inv_03`, `inv_05`, `inv_08`, `inv_11`, `inv_13`), `DeepSeek-OCR-2` with `<|grounding|>Convert the document to markdown.` omitted the white-on-dark-blue banner text (`vendor_name` and `vendor_gstin`). Downstream Instructor extraction faithfully returned `null` rather than inventing missing values.
- **Challenging documents**: Low-quality tilted/noisy scans (`inv_06`, `inv_15`), multi-page 2-page invoices (`inv_05`, `inv_14`), varied date formats (`DD/MM/YYYY`, `DD-Mon-YYYY`, `DD.MM.YYYY`), and missing optional fields (`inv_09`) all achieved 100% accuracy on invoice numbers, dates, and all monetary fields.
