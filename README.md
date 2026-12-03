# Intelligent Invoice Extractor (POC 04)

AI-powered invoice reading, structured extraction, and business validation built with **DeepSeek-OCR-2**, **PyMuPDF**, **Instructor**, **Pydantic**, **Pandas**, and **Streamlit**.

## Architecture & Workflow

1. **PDF Processing (`src/pdf_processor.py`)**: Detects page count and renders PDF pages to PNG images using PyMuPDF.
2. **OCR Engine (`src/ocr_engine.py`)**: Loads `deepseek-ai/DeepSeek-OCR-2` once and runs page-level OCR using the official prompt (`<image>\n<|grounding|>Convert the document to markdown.`), combining multi-page outputs while preserving tables and raw OCR text.
3. **Structured Extraction (`src/extraction.py`)**: Uses **Instructor** (`MD_JSON` mode) with a local OpenAI-compatible LLM (LM Studio or Ollama) to extract an `InvoiceData` Pydantic model without inventing missing fields.
4. **Validation Engine (`src/validation.py`)**: Separates Pydantic schema validation from business validation rules (total reconciliation, line-item sum check, GSTIN format check, date ordering, non-negative monetary values, currency check, and missing field tracking).
5. **Evaluation (`src/evaluation.py`)**: Compares extracted fields against `data/ground_truth/ground_truth.json` with exact numeric comparisons within a defined rounding tolerance.
6. **Dashboard & Export (`app.py`, `src/export.py`)**: Light-themed Streamlit UI with pipeline status, extracted fields, line-item table, PDF vs. OCR inspection tabs, validation breakdown, and JSON/CSV/Markdown downloads.

## Environment Inspection & Hardware Notes

- **GPU**: NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, Blackwell `sm_120`)
- **Driver / CUDA**: Driver `580.167.08`, CUDA `13.0` (`nvcc` `12.8`)
- **Python**: `3.12.3` in dedicated `.venv`
- **PyTorch**: Installed with `--index-url https://download.pytorch.org/whl/cu128` (CUDA 12.8) so Blackwell `sm_120` is natively supported. Do **not** install CUDA 11.8 wheels on RTX 50-series GPUs.
- **Transformers vs. vLLM**:
  - **Chosen**: Hugging Face `transformers==4.46.3` with `_attn_implementation="eager"` (avoids compiling `flash-attn` from source and keeps disk footprint small; `sdpa` is not supported by `DeepseekOCR2ForCausalLM`).
  - **vLLM** is an alternative for dedicated serving, but requires significantly more disk space and dedicated GPU memory.
- **VRAM & Co-located Local LLM Limitation**:
  - `DeepSeek-OCR-2` (~3B parameters, ~6.8 GB BF16 weights) requires ~7.6–9 GB VRAM for full GPU inference.
  - If LM Studio or Ollama simultaneously holds a large model (e.g., `Qwen3.8-27B` using ~13.5 GB VRAM) on the same 16 GB GPU, free VRAM drops below 2 GB.
  - `src/ocr_engine.py` automatically checks `torch.cuda.mem_get_info(0)`: if >= 9 GB VRAM is free, it loads on CUDA (`bf16`); otherwise it falls back to `device_map="auto"` with CPU offload. Note that DeepSeek-OCR-2's `infer()` method requires CUDA to be available and will be slower when layers are offloaded to CPU. For best OCR speed, unload large LLMs from VRAM before running batch OCR or use a smaller extraction model.

## Setup

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` to point to your local OpenAI-compatible LLM server:

- **LM Studio** (default `http://localhost:1234/v1`):
  ```env
  LLM_BASE_URL=http://localhost:1234/v1
  LLM_API_KEY=lm-studio
  LLM_MODEL=qwen3.8-27b
  ```
- **Ollama** (default `http://localhost:11434/v1`):
  ```env
  LLM_BASE_URL=http://localhost:11434/v1
  LLM_API_KEY=ollama
  LLM_MODEL=qwen3.8:27b
  ```

### 3. Model Download

On first run, `deepseek-ai/DeepSeek-OCR-2` (~6.8 GB) is downloaded automatically from Hugging Face. If `hf_xet` stalls on your network, set:

```bash
export HF_HUB_DISABLE_XET=1
```

## Running the Application

```bash
source .venv/bin/activate
streamlit run app.py
```

1. Upload a PDF invoice or choose one of the 15 synthetic Indian invoices in `data/invoices/`.
2. Click **Process Invoice**.
3. Inspect the pipeline stages, extracted fields, line items, raw OCR markdown vs. PDF preview, validation results, and download JSON/CSV/OCR outputs.

## Running Automated Tests

```bash
.venv/bin/python -m pytest tests/ -v
```
