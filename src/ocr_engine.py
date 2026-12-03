from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from dotenv import load_dotenv
from transformers import AutoModel, AutoTokenizer

load_dotenv()

DEFAULT_OCR_PROMPT = "<image>\n<|grounding|>Convert the document to markdown."

_CACHED_MODEL = None
_CACHED_TOKENIZER = None
_CACHED_MODE = None


@dataclass
class OCRPageResult:
    page_number: int
    image_path: Path
    raw_text: str
    clean_markdown: str


@dataclass
class OCRDocumentResult:
    num_pages: int
    pages: List[OCRPageResult]
    combined_raw_text: str
    combined_markdown: str
    inference_mode: str


def html_tables_to_markdown(text: str) -> str:
    """Convert HTML <table> blocks from DeepSeek-OCR-2 into compact Markdown tables."""
    def _convert_table(match: re.Match[str]) -> str:
        table_html = match.group(0)
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.DOTALL | re.IGNORECASE)
        if not rows:
            return table_html
        md_rows: List[str] = []
        for idx, row_html in enumerate(rows):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, flags=re.DOTALL | re.IGNORECASE)
            if not cells:
                continue
            cleaned_cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in cells]
            md_rows.append("| " + " | ".join(cleaned_cells) + " |")
            if idx == 0:
                md_rows.append("| " + " | ".join(["---"] * len(cleaned_cells)) + " |")
        return "\n".join(md_rows) if md_rows else table_html

    return re.sub(r"<table[^>]*>.*?</table>", _convert_table, text, flags=re.DOTALL | re.IGNORECASE)


def strip_grounding_tags(text: str) -> str:
    """Remove DeepSeek-OCR-2 <|ref|>/<|det|> grounding tags and compact tables for clean markdown."""
    cleaned = re.sub(r"<\|ref\|>.*?<\|/ref\|><\|det\|>.*?<\|/det\|>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<\|grounding\|>", "", cleaned)
    cleaned = html_tables_to_markdown(cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_ocr_model(
    model_id: Optional[str] = None,
    attn_impl: Optional[str] = None,
    device_mode: Optional[str] = None,
) -> Tuple[object, object, str]:
    """Load DeepSeek-OCR-2 once and reuse it across invoices."""
    global _CACHED_MODEL, _CACHED_TOKENIZER, _CACHED_MODE

    if _CACHED_MODEL is not None and _CACHED_TOKENIZER is not None:
        return _CACHED_MODEL, _CACHED_TOKENIZER, _CACHED_MODE or "cached"

    resolved_model_id = model_id or os.getenv("OCR_MODEL_ID", "deepseek-ai/DeepSeek-OCR-2")
    resolved_attn = attn_impl or os.getenv("OCR_ATTN_IMPL", "eager")
    resolved_device = device_mode or os.getenv("OCR_DEVICE", "auto")

    tokenizer = AutoTokenizer.from_pretrained(resolved_model_id, trust_remote_code=True)

    free_vram_gb = 0.0
    if torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_vram_gb = free_bytes / (1024**3)

    if resolved_device == "cuda" or (resolved_device == "auto" and free_vram_gb >= 8.0):
        model = (
            AutoModel.from_pretrained(
                resolved_model_id,
                _attn_implementation=resolved_attn,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
            )
            .eval()
            .cuda()
        )
        mode_desc = f"cuda-bf16 (free_vram={free_vram_gb:.2f}GB)"
    elif torch.cuda.is_available():
        raise RuntimeError(
            f"Insufficient free GPU VRAM ({free_vram_gb:.2f} GB free) to load DeepSeek-OCR-2 "
            "(requires ~8-9 GB VRAM in BF16, and upstream modeling_deepseekocr2.py hardcodes CUDA). "
            "Please unload large models from LM Studio/Ollama or free GPU memory and retry."
        )
    else:
        raise RuntimeError(
            "CUDA GPU is required by DeepSeek-OCR-2's official modeling_deepseekocr2.py, "
            "but torch.cuda.is_available() is False."
        )

    _CACHED_MODEL = model
    _CACHED_TOKENIZER = tokenizer
    _CACHED_MODE = mode_desc
    return model, tokenizer, mode_desc


def run_ocr_on_images(
    image_paths: List[Path],
    prompt: str = DEFAULT_OCR_PROMPT,
    base_size: int = 1024,
    image_size: int = 768,
    crop_mode: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> OCRDocumentResult:
    """Run DeepSeek-OCR-2 on a list of page images and combine results."""
    model, tokenizer, mode_desc = load_ocr_model()

    base_size = int(os.getenv("OCR_BASE_SIZE", str(base_size)))
    image_size = int(os.getenv("OCR_IMAGE_SIZE", str(image_size)))
    crop_env = os.getenv("OCR_CROP_MODE")
    if crop_env is not None:
        crop_mode = crop_env.strip().lower() in {"1", "true", "yes"}

    pages: List[OCRPageResult] = []
    total = len(image_paths)

    with tempfile.TemporaryDirectory(prefix="deepseek_ocr2_") as tmp_out:
        for idx, img_path in enumerate(image_paths, start=1):
            if progress_callback:
                progress_callback(idx, total)

            raw_output = model.infer(
                tokenizer,
                prompt=prompt,
                image_file=str(img_path),
                output_path=tmp_out,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                save_results=False,
                eval_mode=True,
            )
            raw_text = str(raw_output or "").strip()
            clean_md = strip_grounding_tags(raw_text)
            pages.append(
                OCRPageResult(
                    page_number=idx,
                    image_path=img_path,
                    raw_text=raw_text,
                    clean_markdown=clean_md,
                )
            )

    if len(pages) == 1:
        combined_raw = pages[0].raw_text
        combined_md = pages[0].clean_markdown
    else:
        combined_raw = "\n\n".join(
            f"<!-- Page {p.page_number} -->\n{p.raw_text}" for p in pages
        )
        combined_md = "\n\n".join(
            f"<!-- Page {p.page_number} -->\n{p.clean_markdown}" for p in pages
        )

    return OCRDocumentResult(
        num_pages=len(pages),
        pages=pages,
        combined_raw_text=combined_raw,
        combined_markdown=combined_md,
        inference_mode=mode_desc,
    )
