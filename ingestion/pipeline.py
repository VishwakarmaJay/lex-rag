"""
LexRAG - Ingestion Pipeline
Orchestrates the full Sprint 1 pipeline:
  PDF → Classify → Extract → Detect Structure → ParsedAct

Usage:
    from lexrag.ingestion.pipeline import ingest_pdf

    result = ingest_pdf(
        pdf_path="data/ipc.pdf",
        act_name="Indian Penal Code 1860",
        act_short="IPC",
        act_year="1860"
    )
    print(f"Ingested {len(result.sections)} sections")
"""

import time
from pathlib import Path
from loguru import logger

from .classifier import classify_pdf
from .extractor import extract_text, stitch_pages
from .structure_detector import detect_structure
from .models import ParsedAct, ActMetadata


def build_page_map(pages) -> dict[int, int]:
    """
    Builds a character-position → page-number map.
    Used for page citations in LegalSection objects.
    """
    page_map = {}
    char_pos = 0
    for page in pages:
        page_map[char_pos] = page.page_num
        char_pos += len(page.clean_text) + 1  # +1 for the \n join
    return page_map


def ingest_pdf(
    pdf_path: str,
    act_name: str,
    act_short: str,
    act_year: str,
    force_fallback_extractor: bool = False
) -> ParsedAct:
    """
    Full Sprint 1 ingestion pipeline.

    1. Classifies the PDF (digital vs scanned)
    2. Extracts text (PyMuPDF primary, pdfplumber fallback)
    3. Stitches pages into full document text
    4. Detects legal structure (chapters, sections, sub-sections)
    5. Returns a ParsedAct ready for indexing in Sprint 2

    Args:
        pdf_path: Path to the PDF file
        act_name: Full act name e.g. "Indian Penal Code 1860"
        act_short: Short code e.g. "IPC"
        act_year: Year string e.g. "1860"
        force_fallback_extractor: Force pdfplumber extraction

    Returns:
        ParsedAct with metadata and all detected sections

    Raises:
        FileNotFoundError: If PDF doesn't exist
        ValueError: If PDF is scanned (not supported in v1)
        RuntimeError: If no sections detected
    """
    start_time = time.time()
    path = Path(pdf_path)

    logger.info("=" * 60)
    logger.info(f"LexRAG Ingestion Pipeline")
    logger.info(f"File   : {path.name}")
    logger.info(f"Act    : {act_name} ({act_short})")
    logger.info("=" * 60)

    # ── Step 1: Classify ──────────────────────────────────────────
    logger.info("[1/4] Classifying PDF...")
    classification = classify_pdf(pdf_path)

    if not classification.is_digital:
        raise ValueError(
            f"PDF appears to be scanned (avg {classification.avg_chars_per_page:.0f} chars/page). "
            f"LexRAG v1 supports digital PDFs only. "
            f"Note: {classification.notes}"
        )

    # ── Step 2: Extract Text ──────────────────────────────────────
    logger.info("[2/4] Extracting text...")
    pages = extract_text(pdf_path, force_fallback=force_fallback_extractor)

    total_chars = sum(p.char_count for p in pages)
    non_empty_pages = sum(1 for p in pages if p.char_count > 0)
    logger.info(
        f"  Extracted {total_chars:,} chars from "
        f"{non_empty_pages}/{len(pages)} pages"
    )

    # ── Step 3: Build page map and stitch ─────────────────────────
    logger.info("[3/4] Building document structure...")
    page_map = build_page_map(pages)
    full_text = stitch_pages(pages)

    # ── Step 4: Detect structure ──────────────────────────────────
    logger.info("[4/4] Detecting legal structure...")
    sections = detect_structure(
        full_text=full_text,
        act_name=act_name,
        act_short=act_short,
        act_year=act_year,
        page_map=page_map
    )

    if not sections:
        raise RuntimeError(
            "No sections detected. The PDF may have unusual formatting. "
            "Check the structure_detector regex patterns against this document."
        )

    # ── Build result ──────────────────────────────────────────────
    elapsed = time.time() - start_time
    chapters = set(s.chapter_num for s in sections)

    metadata = ActMetadata(
        act_name=act_name,
        act_short=act_short,
        act_year=act_year,
        total_sections=len(sections),
        total_chapters=len(chapters),
        source_pdf=str(path.name),
        total_pages=len(pages),
        pdf_type=classification.pdf_type,
        parse_status="success",
        parse_notes=classification.notes or ""
    )

    result = ParsedAct(metadata=metadata, sections=sections)

    logger.info("=" * 60)
    logger.info(f"Ingestion complete in {elapsed:.2f}s")
    logger.info(f"  Sections : {len(sections)}")
    logger.info(f"  Chapters : {len(chapters)}")
    logger.info(f"  Pages    : {len(pages)}")
    logger.info("=" * 60)

    return result


def ingest_pdf_safe(
    pdf_path: str,
    act_name: str,
    act_short: str,
    act_year: str
) -> tuple[ParsedAct | None, str]:
    """
    Safe wrapper around ingest_pdf that catches all exceptions.
    Returns (result, error_message) — error_message is "" on success.
    Useful for batch ingestion where one failure shouldn't stop others.
    """
    try:
        result = ingest_pdf(pdf_path, act_name, act_short, act_year)
        return result, ""
    except FileNotFoundError as e:
        return None, f"File not found: {e}"
    except ValueError as e:
        return None, f"Unsupported PDF: {e}"
    except RuntimeError as e:
        return None, f"Parsing failed: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"