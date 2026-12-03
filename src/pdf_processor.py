from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf


@dataclass
class PDFRenderResult:
    """Result of converting a PDF into page PNG images."""

    pdf_path: Path
    num_pages: int
    page_images: List[Path]


def get_pdf_page_count(pdf_path: str | Path) -> int:
    """Return the number of pages in a PDF file."""
    path = Path(pdf_path)
    with pymupdf.open(path) as doc:
        return len(doc)


def pdf_to_images(
    pdf_path: str | Path,
    output_dir: str | Path,
    dpi: int = 200,
) -> PDFRenderResult:
    """Convert all pages of a PDF into PNG images using PyMuPDF."""
    path = Path(pdf_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    page_images: List[Path] = []

    with pymupdf.open(path) as doc:
        num_pages = len(doc)
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img_path = out_dir / f"{path.stem}_page_{idx:03d}.png"
            pix.save(str(img_path))
            page_images.append(img_path)

    return PDFRenderResult(
        pdf_path=path,
        num_pages=num_pages,
        page_images=page_images,
    )
