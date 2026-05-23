"""
LexRAG - Legal Chunker (Sprint 2)
Converts LegalSection objects from Sprint 1 into embed-ready Chunk objects.

Strategy:
- Primary: one chunk per section (section-level chunking)
- Split:   sections > MAX_TOKENS are split at sub-section boundaries
- Merge:   sections < MIN_TOKENS are merged with their next sibling
- Every chunk carries full metadata so retrieval is self-contained

This is the most critical design decision in the pipeline.
Wrong chunking = wrong retrieval = wrong answers.
"""

from dataclasses import dataclass, field
from loguru import logger
from ingestion.models import LegalSection, ParsedAct

# ── Chunking thresholds ───────────────────────────────────────────────────────
MIN_TOKENS = 30      # Sections smaller than this get merged with next sibling
MAX_TOKENS = 500     # Sections larger than this get split at sub-section level


@dataclass
class Chunk:
    """
    A single embeddable unit.
    Every chunk is fully self-contained — it carries all the metadata
    needed to produce a citation and populate the IRAC output without
    looking anything else up.
    """
    # Identity
    chunk_id: str               # e.g. "IPC_1860_302_0"
    section_id: str             # Back-reference to source LegalSection
    chunk_index: int            # 0 for full section, 1,2,3 for sub-section splits

    # Content
    text: str                   # Text to embed — includes section header prefix
    raw_text: str               # Original section text without prefix

    # Legal metadata (copied from LegalSection)
    act_name: str
    act_short: str
    act_year: str
    chapter_num: str
    chapter_title: str
    section_num: str
    section_title: str
    cross_references: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    has_exception: bool = False
    has_proviso: bool = False
    has_illustration: bool = False
    has_explanation: bool = False

    # Source reference
    page_start: int = 0
    token_count: int = 0

    # Chunk type
    chunk_type: str = "full_section"   # "full_section" | "sub_section" | "merged"

    def to_chroma_document(self) -> dict:
        """
        Converts chunk to ChromaDB document format.
        Returns dict with 'id', 'document', and 'metadata' keys.
        ChromaDB metadata values must be str, int, float, or bool.
        """
        return {
            "id": self.chunk_id,
            "document": self.text,
            "metadata": {
                "section_id": self.section_id,
                "chunk_index": self.chunk_index,
                "act_name": self.act_name,
                "act_short": self.act_short,
                "act_year": self.act_year,
                "chapter_num": self.chapter_num,
                "chapter_title": self.chapter_title,
                "section_num": self.section_num,
                "section_title": self.section_title,
                "cross_references": ",".join(self.cross_references),
                "keywords": ",".join(self.keywords),
                "has_exception": self.has_exception,
                "has_proviso": self.has_proviso,
                "has_illustration": self.has_illustration,
                "has_explanation": self.has_explanation,
                "page_start": self.page_start,
                "token_count": self.token_count,
                "chunk_type": self.chunk_type,
            }
        }

    def get_citation(self) -> str:
        """Formatted citation for IRAC output."""
        return (
            f"Section {self.section_num}, {self.act_name}, "
            f"Chapter {self.chapter_num}, Page {self.page_start}"
        )


def _make_chunk_text(section: LegalSection, raw_text: str) -> str:
    """
    Prepends section identity to text so the embedding captures
    the section number and title as part of the semantic meaning.
    """
    return (
        f"[{section.act_short} Section {section.section_num}] "
        f"{section.section_title}\n\n"
        f"{raw_text}"
    )


def _estimate_tokens(text: str) -> int:
    """Rough estimate: ~4 chars per token for English legal text."""
    return len(text) // 4


def _chunk_full_section(section: LegalSection) -> list[Chunk]:
    """
    Creates a single chunk for the entire section.
    Used when section is within MIN_TOKENS..MAX_TOKENS range.
    """
    text = _make_chunk_text(section, section.full_text)
    return [Chunk(
        chunk_id=f"{section.section_id}_0",
        section_id=section.section_id,
        chunk_index=0,
        text=text,
        raw_text=section.full_text,
        act_name=section.act_name,
        act_short=section.act_short,
        act_year=section.act_year,
        chapter_num=section.chapter_num,
        chapter_title=section.chapter_title,
        section_num=section.section_num,
        section_title=section.section_title,
        cross_references=section.cross_references,
        keywords=section.keywords,
        has_exception=section.has_exception,
        has_proviso=section.has_proviso,
        has_illustration=section.has_illustration,
        has_explanation=section.has_explanation,
        page_start=section.page_start,
        token_count=_estimate_tokens(text),
        chunk_type="full_section"
    )]


def _chunk_by_subsection(section: LegalSection) -> list[Chunk]:
    """
    Splits a long section into one chunk per sub-section.
    Falls back to full_section if no sub-sections exist.
    """
    if not section.sub_sections:
        logger.debug(
            f"Section {section.section_num} is long but has no sub-sections. "
            f"Keeping as single chunk."
        )
        return _chunk_full_section(section)

    chunks = []
    for i, sub in enumerate(section.sub_sections):
        sub_text = f"({sub.number}) {sub.text}"
        text = _make_chunk_text(section, sub_text)
        chunks.append(Chunk(
            chunk_id=f"{section.section_id}_{i}",
            section_id=section.section_id,
            chunk_index=i,
            text=text,
            raw_text=sub_text,
            act_name=section.act_name,
            act_short=section.act_short,
            act_year=section.act_year,
            chapter_num=section.chapter_num,
            chapter_title=section.chapter_title,
            section_num=section.section_num,
            section_title=section.section_title,
            cross_references=section.cross_references,
            keywords=section.keywords,
            has_exception=section.has_exception,
            has_proviso=section.has_proviso,
            has_illustration=section.has_illustration,
            has_explanation=section.has_explanation,
            page_start=section.page_start,
            token_count=_estimate_tokens(text),
            chunk_type="sub_section"
        ))
    return chunks


def chunk_sections(sections: list[LegalSection]) -> list[Chunk]:
    """
    Main chunking function. One chunk per section, with large sections split:

    1. Section > MAX_TOKENS  → split at sub-section boundaries
    2. Otherwise             → one chunk per section

    Every section is emitted as its own chunk carrying its own section_num, so
    every section is independently retrievable and citation-verifiable. We do
    NOT merge small sections — a previous merge strategy swallowed the *next*
    section's number (e.g. IT Act 66C absorbed 66D), silently dropping real
    sections from the index. In a legal tool that is unacceptable; a slightly
    small chunk is a far lesser cost than a missing section.

    Args:
        sections: List of LegalSection from Sprint 1 pipeline

    Returns:
        List of Chunk objects ready for embedding and indexing
    """
    if not sections:
        return []

    all_chunks: list[Chunk] = []
    split_count = 0
    normal_count = 0

    for section in sections:
        token_count = _estimate_tokens(section.full_text)

        # ── Too large → split at sub-section boundaries ───────────────────
        if token_count > MAX_TOKENS:
            all_chunks.extend(_chunk_by_subsection(section))
            split_count += 1
        # ── Otherwise → one chunk per section ─────────────────────────────
        else:
            all_chunks.extend(_chunk_full_section(section))
            normal_count += 1

    logger.info(
        f"Chunking complete: {len(all_chunks)} chunks from {len(sections)} sections "
        f"(normal={normal_count}, split={split_count})"
    )
    return all_chunks


def chunk_parsed_act(parsed_act: ParsedAct) -> list[Chunk]:
    """
    Convenience wrapper: chunks all sections from a ParsedAct.
    """
    logger.info(
        f"Chunking {parsed_act.metadata.act_short} "
        f"({len(parsed_act.sections)} sections)..."
    )
    return chunk_sections(parsed_act.sections)
