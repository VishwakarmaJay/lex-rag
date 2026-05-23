"""
LexRAG - PDF Text Extractor
Extracts clean text from digital PDFs using PyMuPDF as primary
and pdfplumber as fallback for complex layouts.

Handles:
- Page-by-page extraction with page number tracking
- Header/footer/page number stripping
- Cross-page section stitching
"""

import re
import fitz  # PyMuPDF
import pdfplumber
from dataclasses import dataclass
from loguru import logger


@dataclass
class PageText:
    """Raw text extracted from a single page."""
    page_num: int       # 1-based page number
    raw_text: str       # Text before noise removal
    clean_text: str     # Text after header/footer/page-num stripping
    char_count: int     # Length of clean text


# ──────────────────────────────────────────────────────────────────────────────
# Noise patterns to strip from extracted text
# ──────────────────────────────────────────────────────────────────────────────
NOISE_PATTERNS = [
    # Standalone page numbers (a number alone on a line)
    re.compile(r'^\s*\d{1,4}\s*$', re.MULTILINE),
    # "Page X of Y" variants
    re.compile(r'Page\s+\d+\s+of\s+\d+', re.IGNORECASE),
    # Common running headers for Indian law books
    re.compile(r'^\s*THE INDIAN PENAL CODE\s*$', re.MULTILINE | re.IGNORECASE),
    re.compile(r'^\s*INFORMATION TECHNOLOGY ACT\s*$', re.MULTILINE | re.IGNORECASE),
    re.compile(r'^\s*CODE OF CRIMINAL PROCEDURE\s*$', re.MULTILINE | re.IGNORECASE),
    re.compile(r'^\s*PREVENTION OF CORRUPTION ACT\s*$', re.MULTILINE | re.IGNORECASE),
    # Footer copyright/publisher lines
    re.compile(r'^\s*©.*$', re.MULTILINE),
    re.compile(r'^\s*All rights reserved.*$', re.MULTILINE | re.IGNORECASE),
]


def _strip_noise(text: str) -> str:
    """Remove headers, footers, and page numbers from extracted text."""
    for pattern in NOISE_PATTERNS:
        text = pattern.sub('', text)
    # Collapse 3+ consecutive blank lines into 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def extract_text_pymupdf(pdf_path: str) -> list[PageText]:
    """
    Primary extractor using PyMuPDF.
    Fast, accurate for standard digital law PDFs.

    Returns list of PageText objects, one per page.
    """
    logger.info(f"Extracting text with PyMuPDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc):
        raw = page.get_text("text")
        clean = _strip_noise(raw)
        pages.append(PageText(
            page_num=i + 1,
            raw_text=raw,
            clean_text=clean,
            char_count=len(clean)
        ))

    doc.close()
    total_chars = sum(p.char_count for p in pages)
    logger.info(f"PyMuPDF extracted {len(pages)} pages, {total_chars:,} total chars")
    return pages


def extract_text_pdfplumber(pdf_path: str) -> list[PageText]:
    """
    Fallback extractor using pdfplumber.
    Better at multi-column layouts and complex table structures.

    Returns list of PageText objects, one per page.
    """
    logger.info(f"Extracting text with pdfplumber: {pdf_path}")
    pages = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            raw = page.extract_text() or ""
            clean = _strip_noise(raw)
            pages.append(PageText(
                page_num=i + 1,
                raw_text=raw,
                clean_text=clean,
                char_count=len(clean)
            ))

    total_chars = sum(p.char_count for p in pages)
    logger.info(f"pdfplumber extracted {len(pages)} pages, {total_chars:,} total chars")
    return pages


def extract_text(pdf_path: str, force_fallback: bool = False) -> list[PageText]:
    """
    Smart extractor. Uses PyMuPDF first. If output looks poor
    (very low avg chars per page), falls back to pdfplumber.

    Args:
        pdf_path: Path to the PDF
        force_fallback: Force pdfplumber regardless of PyMuPDF quality

    Returns:
        list of PageText objects
    """
    if force_fallback:
        return extract_text_pdfplumber(pdf_path)

    pages = extract_text_pymupdf(pdf_path)

    # Quality check: if avg chars < 150 per page, try pdfplumber
    non_empty = [p for p in pages if p.char_count > 0]
    avg_chars = sum(p.char_count for p in non_empty) / len(non_empty) if non_empty else 0

    if avg_chars < 150 and len(pages) > 5:
        logger.warning(
            f"PyMuPDF avg chars/page = {avg_chars:.0f} — low quality. "
            f"Trying pdfplumber fallback."
        )
        fallback_pages = extract_text_pdfplumber(pdf_path)
        non_empty_fb = [p for p in fallback_pages if p.char_count > 0]
        avg_chars_fb = sum(p.char_count for p in non_empty_fb) / len(non_empty_fb) if non_empty_fb else 0

        if avg_chars_fb > avg_chars:
            logger.info(f"pdfplumber better ({avg_chars_fb:.0f} vs {avg_chars:.0f}). Using fallback.")
            return fallback_pages
        else:
            logger.info("PyMuPDF still better despite low chars. Keeping original.")

    return pages


def stitch_pages(pages: list[PageText]) -> str:
    """
    Joins all page texts into one continuous string.
    Used for structure detection which works on the full document.
    """
    return "\n".join(p.clean_text for p in pages if p.clean_text)