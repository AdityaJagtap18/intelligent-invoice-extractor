from __future__ import annotations

import json
import os
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.evaluation import evaluate_single_invoice
from src.export import invoice_to_csv_str, invoice_to_json_str, invoice_to_summary_df, save_outputs
from src.extraction import detect_llm_backend, extract_invoice_data
from src.ocr_engine import load_ocr_model, run_ocr_on_images
from src.pdf_processor import get_pdf_page_count, pdf_to_images
from src.validation import validate_invoice

PROJECT_ROOT = Path(__file__).resolve().parent
INVOICES_DIR = PROJECT_ROOT / "data" / "invoices"
GT_PATH = PROJECT_ROOT / "data" / "ground_truth" / "ground_truth.json"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

PIPELINE_STAGES = [
    "PDF uploaded",
    "PDF converted into images",
    "DeepSeek-OCR-2 processing",
    "OCR output generated",
    "Instructor extraction",
    "Pydantic validation",
    "Results generated",
]


def _fmt_money(val: Decimal | None, currency: str | None) -> str:
    if val is None:
        return "—"
    prefix = f"{currency} " if currency else ""
    return f"{prefix}{val:,.2f}"


@st.cache_resource(show_spinner="Loading DeepSeek-OCR-2 model (one-time)...")
def get_cached_ocr_model() -> str:
    _, _, mode_desc = load_ocr_model()
    return mode_desc


def _render_pipeline(stage_states: Dict[str, str]) -> None:
    cols = st.columns(len(PIPELINE_STAGES))
    icon_map = {
        "pending": "⏳",
        "running": "🔄",
        "done": "✅",
        "error": "❌",
    }
    for col, stage in zip(cols, PIPELINE_STAGES):
        state = stage_states.get(stage, "pending")
        icon = icon_map.get(state, "⏳")
        col.markdown(f"**{icon} {stage}**")


def main() -> None:
    st.set_page_config(
        page_title="Intelligent Invoice Extractor",
        page_icon="🧾",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Light-themed clean styling
    st.markdown(
        """
        <style>
        .stApp { background-color: #F8FAFC; color: #0F172A; }
        .metric-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 12px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Intelligent Invoice Extractor")
    st.caption("AI-powered invoice reading and structured data extraction.")

    # Sidebar configuration
    backend_cfg = detect_llm_backend()
    with st.sidebar:
        st.header("Configuration")
        st.info(f"Detected LLM backend: **{backend_cfg.provider_name}**")
        llm_base_url = st.text_input("LLM Base URL", value=backend_cfg.base_url)
        llm_model = st.text_input("LLM Model", value=backend_cfg.model)
        llm_api_key = st.text_input("LLM API Key", value=backend_cfg.api_key, type="password")
        dpi = st.slider("PDF Render DPI", min_value=120, max_value=300, value=200, step=20)
        tolerance = st.number_input("Validation Tolerance", min_value=0.0, max_value=10.0, value=1.0, step=0.5)

    # Section A — Upload Invoice
    st.subheader("A. Upload Invoice")
    col_up, col_sample = st.columns(2)

    with col_up:
        uploaded_file = st.file_uploader("Upload a PDF invoice", type=["pdf"])

    sample_files = sorted(INVOICES_DIR.glob("*.pdf")) if INVOICES_DIR.exists() else []
    sample_names = ["— Select a sample invoice —"] + [p.name for p in sample_files]
    with col_sample:
        selected_sample = st.selectbox("Or choose a sample invoice", options=sample_names)

    active_pdf_path: Path | None = None
    active_stem: str | None = None

    if uploaded_file is not None:
        tmp_dir = Path(tempfile.gettempdir()) / "invoice_extractor_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        active_pdf_path = tmp_dir / uploaded_file.name
        active_pdf_path.write_bytes(uploaded_file.getvalue())
        active_stem = active_pdf_path.stem
    elif selected_sample != "— Select a sample invoice —":
        active_pdf_path = INVOICES_DIR / selected_sample
        active_stem = active_pdf_path.stem

    num_pages = None
    if active_pdf_path and active_pdf_path.exists():
        num_pages = get_pdf_page_count(active_pdf_path)
        info_c1, info_c2 = st.columns([3, 1])
        info_c1.success(f"Selected: **{active_pdf_path.name}**")
        info_c2.metric("Pages", num_pages)

    process_clicked = st.button(
        "Process Invoice",
        type="primary",
        disabled=active_pdf_path is None,
    )

    # Section B — Processing Pipeline
    st.subheader("B. Processing Pipeline")
    pipeline_placeholder = st.empty()
    stage_states = {s: "pending" for s in PIPELINE_STAGES}
    if active_pdf_path is not None:
        stage_states["PDF uploaded"] = "done"

    if process_clicked and active_pdf_path is not None and active_stem is not None:
        with pipeline_placeholder.container():
            _render_pipeline(stage_states)

        status_box = st.empty()
        try:
            # Stage 2: Convert PDF to images
            stage_states["PDF converted into images"] = "running"
            with pipeline_placeholder.container():
                _render_pipeline(stage_states)
            status_box.info("Converting PDF pages to images with PyMuPDF...")
            with tempfile.TemporaryDirectory(prefix="inv_pages_") as pages_dir:
                render_res = pdf_to_images(active_pdf_path, pages_dir, dpi=dpi)
                stage_states["PDF converted into images"] = "done"

                # Stage 3: DeepSeek-OCR-2 processing
                stage_states["DeepSeek-OCR-2 processing"] = "running"
                with pipeline_placeholder.container():
                    _render_pipeline(stage_states)
                status_box.info("Loading DeepSeek-OCR-2 and running OCR on pages...")
                ocr_mode = get_cached_ocr_model()
                ocr_res = run_ocr_on_images(render_res.page_images)
                stage_states["DeepSeek-OCR-2 processing"] = "done"

            # Stage 4: OCR output generated
            stage_states["OCR output generated"] = "done"
            with pipeline_placeholder.container():
                _render_pipeline(stage_states)

            # Stage 5: Instructor extraction
            stage_states["Instructor extraction"] = "running"
            with pipeline_placeholder.container():
                _render_pipeline(stage_states)
            status_box.info(f"Extracting structured fields via Instructor ({llm_model})...")
            invoice_data = extract_invoice_data(
                ocr_res.combined_markdown or ocr_res.combined_raw_text,
                base_url=llm_base_url,
                api_key=llm_api_key,
                model=llm_model,
            )
            stage_states["Instructor extraction"] = "done"

            # Stage 6: Pydantic validation
            stage_states["Pydantic validation"] = "running"
            with pipeline_placeholder.container():
                _render_pipeline(stage_states)
            val_report = validate_invoice(invoice_data, tolerance=Decimal(str(tolerance)))
            stage_states["Pydantic validation"] = "done"

            # Stage 7: Save & Results generated
            saved_paths = save_outputs(
                stem=active_stem,
                raw_ocr_markdown=ocr_res.combined_raw_text,
                invoice=invoice_data,
                validation=val_report,
                outputs_root=OUTPUTS_DIR,
            )
            stage_states["Results generated"] = "done"
            with pipeline_placeholder.container():
                _render_pipeline(stage_states)
            status_box.success(f"Processing complete! (OCR backend: {ocr_mode})")

            st.session_state["last_result"] = {
                "stem": active_stem,
                "pdf_path": str(active_pdf_path),
                "page_images_bytes": [
                    # Re-render lightweight preview images for tab display
                ],
                "ocr_raw": ocr_res.combined_raw_text,
                "ocr_markdown": ocr_res.combined_markdown,
                "invoice": invoice_data,
                "validation": val_report,
                "saved_paths": {k: str(v) for k, v in saved_paths.items()},
            }
        except Exception as exc:
            for s in PIPELINE_STAGES:
                if stage_states[s] == "running":
                    stage_states[s] = "error"
            with pipeline_placeholder.container():
                _render_pipeline(stage_states)
            status_box.error(f"Processing failed: {exc}")
    else:
        with pipeline_placeholder.container():
            _render_pipeline(stage_states)

    res = st.session_state.get("last_result")
    if not res:
        return

    invoice = res["invoice"]
    val_report = res["validation"]
    curr = invoice.currency

    # Section C — Extracted Invoice Information
    st.subheader("C. Extracted Invoice Information")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vendor", invoice.vendor_name or "—")
    c2.metric("Invoice Number", invoice.invoice_number or "—")
    c3.metric("Invoice Date", invoice.invoice_date.isoformat() if invoice.invoice_date else "—")
    c4.metric("Grand Total", _fmt_money(invoice.grand_total, curr))

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Vendor & Customer Details**")
        st.write(
            {
                "Vendor Name": invoice.vendor_name,
                "Vendor Address": invoice.vendor_address,
                "Vendor GSTIN": invoice.vendor_gstin,
                "Customer Name": invoice.customer_name,
                "Customer GSTIN": invoice.customer_gstin,
                "Due Date": invoice.due_date.isoformat() if invoice.due_date else None,
                "Payment Terms": invoice.payment_terms,
            }
        )
    with d2:
        st.markdown("**Financial & GST Summary**")
        st.write(
            {
                "Currency": invoice.currency,
                "Subtotal": _fmt_money(invoice.subtotal, curr),
                "Discount": _fmt_money(invoice.discount, curr),
                "CGST": _fmt_money(invoice.cgst, curr),
                "SGST": _fmt_money(invoice.sgst, curr),
                "IGST": _fmt_money(invoice.igst, curr),
                "Total Tax": _fmt_money(invoice.total_tax, curr),
                "Grand Total": _fmt_money(invoice.grand_total, curr),
            }
        )

    # Section D — Line Items
    st.subheader("D. Line Items")
    if invoice.line_items:
        items_df = pd.DataFrame([item.model_dump(mode="json") for item in invoice.line_items])
        items_df = items_df.rename(
            columns={
                "description": "Description",
                "quantity": "Quantity",
                "unit_price": "Unit Price",
                "tax_rate": "Tax Rate (%)",
                "amount": "Amount",
            }
        )
        st.dataframe(items_df, use_container_width=True, hide_index=True)
    else:
        st.warning("No line items extracted.")

    # Section E — OCR Inspection
    st.subheader("E. OCR Inspection")
    tab_pdf, tab_ocr = st.tabs(["Original Invoice PDF Preview", "Raw DeepSeek-OCR-2 Output"])
    with tab_pdf:
        pdf_p = Path(res["pdf_path"])
        if pdf_p.exists():
            with tempfile.TemporaryDirectory() as prev_dir:
                prev_res = pdf_to_images(pdf_p, prev_dir, dpi=130)
                for idx, img_p in enumerate(prev_res.page_images, start=1):
                    st.image(str(img_p), caption=f"Page {idx}", use_container_width=True)
    with tab_ocr:
        st.markdown("**Cleaned Markdown**")
        st.markdown(res["ocr_markdown"] or "_Empty_")
        with st.expander("Raw OCR Output (with grounding tags)"):
            st.code(res["ocr_raw"], language="markdown")

    # Section F — Validation Results
    st.subheader("F. Validation Results")
    v1, v2, v3 = st.columns(3)
    v1.metric("Schema Validation", "PASS" if val_report.schema_valid else "FAIL")
    v2.metric("Business Validation", "PASS" if val_report.business_valid else "FAIL")
    reconciled = val_report.reconciliation.get("reconciled")
    v3.metric(
        "Amount Reconciliation",
        "PASS" if reconciled is True else ("FAIL" if reconciled is False else "N/A"),
    )

    if val_report.schema_errors:
        st.error("Schema Validation Errors:\n" + "\n".join(f"- {e}" for e in val_report.schema_errors))
    if val_report.business_failures:
        st.error("Business Validation Failures:\n" + "\n".join(f"- {e}" for e in val_report.business_failures))
    if val_report.warnings:
        st.warning("Extraction Warnings:\n" + "\n".join(f"- {w}" for w in val_report.warnings))
    if val_report.missing_fields:
        st.info("Missing / Null Fields: " + ", ".join(val_report.missing_fields))
    if val_report.reconciliation:
        with st.expander("Reconciliation Details"):
            st.json(val_report.reconciliation)

    # Optional Ground-Truth Accuracy Check for sample invoices
    if GT_PATH.exists():
        gt_all = json.loads(GT_PATH.read_text(encoding="utf-8"))
        if res["stem"] in gt_all:
            st.subheader("Accuracy Check vs Ground Truth")
            ev = evaluate_single_invoice(res["stem"], invoice, gt_all[res["stem"]])
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Fields Evaluated", ev.total_fields)
            e2.metric("Correct", ev.correct_fields)
            e3.metric("Incorrect / Missing", f"{ev.incorrect_fields} / {ev.missing_fields}")
            e4.metric("Accuracy", f"{ev.accuracy * 100:.1f}%")
            ev_df = pd.DataFrame(
                [
                    {
                        "Field": c.field_name,
                        "Expected": c.expected,
                        "Extracted": c.extracted,
                        "Status": c.status,
                    }
                    for c in ev.comparisons
                ]
            )
            st.dataframe(ev_df, use_container_width=True, hide_index=True)

    # Section G — Export
    st.subheader("G. Export")
    ex1, ex2, ex3 = st.columns(3)
    ex1.download_button(
        label="Download Extracted Invoice JSON",
        data=invoice_to_json_str(invoice),
        file_name=f"{res['stem']}_extracted.json",
        mime="application/json",
    )
    ex2.download_button(
        label="Download Invoice Summary CSV",
        data=invoice_to_csv_str(invoice),
        file_name=f"{res['stem']}_summary.csv",
        mime="text/csv",
    )
    ex3.download_button(
        label="Download Raw OCR Output",
        data=res["ocr_raw"],
        file_name=f"{res['stem']}_ocr.md",
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()
