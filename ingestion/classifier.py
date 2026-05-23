"""
LexRAG - PDF Classifier
Determines whether a PDF is digitally born (text extractable)
or scanned (image only). Also extracts basic metadata.
"""

import fitz  # PyMuPDF
from pathlib import Path
from loguru import logger


class PDFClassificationResult:
    def __init__(
        self,
        pdf_path: str,
        is_digital: bool,
        page_count: int,
        text_page_count: int,
        file_size_kb: float,
        avg_chars_per_page: float,
        notes: str = ""
    ):
        self.pdf_path = pdf_path
        self.is_digital = is_digital
        self.page_count = page_count
        self.text_page_count = text_page_count
        self.file_size_kb = file_size_kb
        self.avg_chars_per_page = avg_chars_per_page
        self.notes = notes
        self.pdf_type = "digital" if is_digital else "scanned"

    def __repr__(self):
        return (
            f"PDFClassificationResult("
            f"type={self.pdf_type}, "
            f"pages={self.page_count}, "
            f"text_pages={self.text_page_count}, "
            f"avg_chars={self.avg_chars_per_page:.0f})"
        )


def classify_pdf(pdf_path: str) -> PDFClassificationResult:
    """
    Classifies a PDF as digital or scanned.

    Strategy:
    - Sample up to 10 pages spread across the document
    - Count characters extracted from each sampled page
    - If avg chars per sampled page > threshold → digital
    - If most pages yield near-zero text → scanned

    Args:
        pdf_path: Path to the PDF file

    Returns:
        PDFClassificationResult with classification and metadata
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not path.suffix.lower() == ".pdf":
        raise ValueError(f"File is not a PDF: {pdf_path}")

    file_size_kb = path.stat().st_size / 1024
    doc = fitz.open(pdf_path)
    page_count = len(doc)

    logger.info(f"Classifying PDF: {path.name} ({page_count} pages, {file_size_kb:.1f} KB)")

    # Sample up to 10 pages spread across the document
    sample_size = min(10, page_count)
    step = max(1, page_count // sample_size)
    sample_indices = list(range(0, page_count, step))[:sample_size]

    char_counts = []
    text_page_count = 0

    for idx in sample_indices:
        page = doc[idx]
        text = page.get_text("text")
        # Strip whitespace-only content
        clean_text = text.strip()
        char_count = len(clean_text)
        char_counts.append(char_count)
        if char_count > 50:   # Page has meaningful text
            text_page_count += 1

    doc.close()

    avg_chars = sum(char_counts) / len(char_counts) if char_counts else 0

    # Classification thresholds
    # < 100 avg chars → almost certainly scanned
    # > 200 avg chars → almost certainly digital
    # 100–200 → mixed, treat as digital but note it
    is_digital = avg_chars > 100
    notes = ""

    if avg_chars < 50:
        notes = "Very low text density — likely scanned. OCR required."
    elif avg_chars < 200:
        notes = "Low text density — may be mixed digital/scanned. Verify output."
    elif text_page_count < sample_size * 0.7:
        notes = f"Only {text_page_count}/{sample_size} sampled pages have text — partial scan possible."

    result = PDFClassificationResult(
        pdf_path=pdf_path,
        is_digital=is_digital,
        page_count=page_count,
        text_page_count=text_page_count,
        file_size_kb=file_size_kb,
        avg_chars_per_page=avg_chars,
        notes=notes
    )

    logger.info(f"Classification: {result.pdf_type} | avg_chars={avg_chars:.0f} | {notes or 'Clean digital PDF'}")
    return result