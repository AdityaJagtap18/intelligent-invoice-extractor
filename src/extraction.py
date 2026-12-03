from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional
from urllib.error import URLError
from urllib.request import urlopen

import instructor
from dotenv import load_dotenv
from openai import OpenAI

from src.invoice_schema import InvoiceData

load_dotenv()

EXTRACTION_SYSTEM_PROMPT = """You are a precise financial document extraction engine.
Extract structured invoice fields from the provided OCR markdown/text.

Rules:
1. Extract ONLY information explicitly present in the OCR text.
2. NEVER invent, guess, or extrapolate missing values. Return null for any field not present.
3. Do NOT alter or "fix" numbers so that totals reconcile; preserve the exact numbers shown on the invoice.
4. Use ISO dates (YYYY-MM-DD) when parsing dates.
5. Use 3-letter currency codes (e.g., INR for ₹ / Rs. / INR).
6. Extract every line item present in the invoice table(s), preserving description, quantity, unit_price, tax_rate, and amount."""


@dataclass
class LLMBackendConfig:
    base_url: str
    api_key: str
    model: str
    provider_name: str


def _is_endpoint_reachable(url: str, timeout: float = 1.5) -> bool:
    try:
        with urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except (URLError, OSError, ValueError):
        return False


def detect_llm_backend() -> LLMBackendConfig:
    """Resolve OpenAI-compatible local LLM endpoint from env vars or running local services."""
    env_base_url = os.getenv("LLM_BASE_URL")
    env_api_key = os.getenv("LLM_API_KEY", "local-llm")
    env_model = os.getenv("LLM_MODEL")

    if env_base_url and env_model:
        return LLMBackendConfig(
            base_url=env_base_url.rstrip("/"),
            api_key=env_api_key,
            model=env_model,
            provider_name="configured-env",
        )

    # Check LM Studio (default port 1234)
    if _is_endpoint_reachable("http://localhost:1234/v1/models"):
        return LLMBackendConfig(
            base_url=env_base_url or "http://localhost:1234/v1",
            api_key=env_api_key or "lm-studio",
            model=env_model or "qwen3.8-27b",
            provider_name="LM Studio",
        )

    # Check Ollama (default port 11434)
    if _is_endpoint_reachable("http://localhost:11434/api/tags"):
        return LLMBackendConfig(
            base_url=env_base_url or "http://localhost:11434/v1",
            api_key=env_api_key or "ollama",
            model=env_model or "qwen3.8:27b",
            provider_name="Ollama",
        )

    return LLMBackendConfig(
        base_url=env_base_url or "http://localhost:1234/v1",
        api_key=env_api_key or "lm-studio",
        model=env_model or "qwen3.8-27b",
        provider_name="fallback-default",
    )


def extract_invoice_data(
    ocr_text: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_retries: int = 2,
) -> InvoiceData:
    """Extract structured InvoiceData from raw OCR text using Instructor + local OpenAI-compatible LLM."""
    if not ocr_text or not ocr_text.strip():
        raise ValueError("OCR text is empty; cannot extract invoice data.")

    cfg = detect_llm_backend()
    resolved_base_url = (base_url or cfg.base_url).rstrip("/")
    resolved_api_key = api_key or cfg.api_key
    resolved_model = model or cfg.model

    raw_client = OpenAI(
        base_url=resolved_base_url,
        api_key=resolved_api_key,
    )
    client = instructor.from_openai(raw_client, mode=instructor.Mode.MD_JSON)

    return client.chat.completions.create(
        model=resolved_model,
        response_model=InvoiceData,
        max_retries=max_retries,
        temperature=0.0,
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Extract the structured invoice data from the following OCR output.\n\n"
                    f"--- OCR START ---\n{ocr_text}\n--- OCR END ---"
                ),
            },
        ],
    )
