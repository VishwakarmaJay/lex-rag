"""
LexRAG - Legal Structure Detector
Parses raw extracted text into a structured hierarchy:
  Act → Chapter → Section → Sub-section → Clause

Handles Indian legal document conventions including:
- IPC style: "302. Punishment for murder."
- IT Act style: "Section 66D. Punishment for cheating..."
- Numbered sub-sections: (1), (2), (3)
- Lettered clauses: (a), (b), (c)
- Provisos, Exceptions, Illustrations, Explanations
- Cross-references: "as defined in section 2(b)"
"""

import re
from dataclasses import dataclass, field
from loguru import logger
from .models import LegalSection, SubSection


# ──────────────────────────────────────────────────────────────────────────────
# Regex Patterns
# ──────────────────────────────────────────────────────────────────────────────

# Chapter patterns
# Matches: "CHAPTER I", "CHAPTER XVI", "CHAPTER 1", "CHAPTER - I"
CHAPTER_PATTERN = re.compile(
    r'CHAPTER\s*[-–]?\s*([IVXLCDM\d]+)\s*\n\s*([^\n]{3,80})',
    re.IGNORECASE
)

# Section declaration patterns (multiple formats used across Indian acts)
# Format 1: "302. Punishment for murder." (IPC style - bare number)
# Format 2: "Section 66D. Punishment..." (IT Act style - "Section" prefix)
# Format 3: "S. 420. Cheating..." (abbreviated prefix)
# Format 4: "2. Definitions." (short definition sections)
SECTION_PATTERNS = [
    # "Section 66D. Title." or "Section 66D - Title"
    re.compile(
        r'^(?:Section|Sec\.?)\s+(\d+[A-Za-z]?)\s*[.\-–]\s*([^\n.]{3,120}\.?)',
        re.MULTILINE | re.IGNORECASE
    ),
    # "302. Punishment for murder." (IPC bare number style)
    re.compile(
        r'^(\d{1,3}[A-Za-z]?)\.\s+([A-Z][^\n.]{3,120}\.)',
        re.MULTILINE
    ),
    # "S. 420. Cheating."
    re.compile(
        r'^S\.\s*(\d+[A-Za-z]?)\.\s+([A-Z][^\n.]{3,120}\.)',
        re.MULTILINE
    ),
]

# Sub-section pattern: "(1) text..." or "1. text..."
SUBSECTION_PATTERN = re.compile(
    r'^\((\d+)\)\s+(.+?)(?=^\(\d+\)|\Z)',
    re.MULTILINE | re.DOTALL
)

# Clause pattern: "(a) text..."
CLAUSE_PATTERN = re.compile(
    r'^\(([a-z])\)\s+(.+?)(?=^\([a-z]\)|\Z)',
    re.MULTILINE | re.DOTALL
)

# Cross-reference pattern: "section 300", "Section 2(b)", "s. 420"
CROSS_REF_PATTERN = re.compile(
    r'(?:section|sec\.|s\.)\s+(\d+[A-Za-z]?)(?:\s*\((\d+)\))?',
    re.IGNORECASE
)

# Special clause markers
PROVISO_PATTERN = re.compile(r'\bProvided that\b', re.IGNORECASE)
EXCEPTION_PATTERN = re.compile(r'^Exception\s*[\d—\-]', re.MULTILINE | re.IGNORECASE)
ILLUSTRATION_PATTERN = re.compile(r'^Illustration[s]?[\s\-—]', re.MULTILINE | re.IGNORECASE)
EXPLANATION_PATTERN = re.compile(r'^Explanation\s*[\d—\-]?', re.MULTILINE | re.IGNORECASE)


# ──────────────────────────────────────────────────────────────────────────────
# Internal data structure for raw detected sections
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RawSection:
    section_num: str
    section_title: str
    text: str
    chapter_num: str = ""
    chapter_title: str = ""
    char_start: int = 0    # Character position in full document text


# ──────────────────────────────────────────────────────────────────────────────
# Chapter detector
# ──────────────────────────────────────────────────────────────────────────────

def detect_chapters(full_text: str) -> list[dict]:
    """
    Finds all chapter declarations in the document.
    Returns list of {num, title, char_pos} dicts.
    """
    chapters = []
    for match in CHAPTER_PATTERN.finditer(full_text):
        chapters.append({
            "num": match.group(1).strip().upper(),
            "title": match.group(2).strip(),
            "char_pos": match.start()
        })
    logger.info(f"Detected {len(chapters)} chapters")
    return chapters


# ──────────────────────────────────────────────────────────────────────────────
# Section detector
# ──────────────────────────────────────────────────────────────────────────────

def detect_sections(full_text: str) -> list[RawSection]:
    """
    Finds all section declarations across all pattern variants.
    Deduplicates by section number, preferring earlier matches.

    Returns list of RawSection with position info for text slicing.
    """
    all_matches = []

    for pattern in SECTION_PATTERNS:
        for match in pattern.finditer(full_text):
            all_matches.append({
                "num": match.group(1).strip(),
                "title": match.group(2).strip().rstrip('.'),
                "char_start": match.start(),
            })

    # Sort all matches by position in document
    all_matches.sort(key=lambda x: x["char_start"])

    # Deduplicate: if same section_num appears twice, keep first
    seen_nums = set()
    unique_matches = []
    for m in all_matches:
        if m["num"] not in seen_nums:
            seen_nums.add(m["num"])
            unique_matches.append(m)

    # Extract section body text: from section start to next section start
    raw_sections = []
    for i, m in enumerate(unique_matches):
        start = m["char_start"]
        end = unique_matches[i + 1]["char_start"] if i + 1 < len(unique_matches) else len(full_text)
        section_text = full_text[start:end].strip()

        raw_sections.append(RawSection(
            section_num=m["num"],
            section_title=m["title"],
            text=section_text,
            char_start=start
        ))

    logger.info(f"Detected {len(raw_sections)} sections")
    return raw_sections


# ──────────────────────────────────────────────────────────────────────────────
# Assign chapters to sections
# ──────────────────────────────────────────────────────────────────────────────

def assign_chapters_to_sections(
    raw_sections: list[RawSection],
    chapters: list[dict]
) -> None:
    """
    For each section, finds which chapter it belongs to based on
    character position. Mutates raw_sections in place.
    """
    if not chapters:
        for s in raw_sections:
            s.chapter_num = "I"
            s.chapter_title = "General"
        return

    for section in raw_sections:
        # Find the last chapter that starts before this section
        current_chapter = chapters[0]
        for chapter in chapters:
            if chapter["char_pos"] <= section.char_start:
                current_chapter = chapter
            else:
                break
        section.chapter_num = current_chapter["num"]
        section.chapter_title = current_chapter["title"]


# ──────────────────────────────────────────────────────────────────────────────
# Sub-section and clause parser
# ──────────────────────────────────────────────────────────────────────────────

def parse_sub_sections(section_text: str) -> list[SubSection]:
    """
    Extracts numbered sub-sections (1), (2), (3) from section text.
    For each sub-section, also extracts lettered clauses (a), (b).
    """
    sub_sections = []
    matches = list(SUBSECTION_PATTERN.finditer(section_text))

    if not matches:
        return sub_sections

    for match in matches:
        sub_text = match.group(2).strip()
        # Extract clauses within this sub-section
        clauses = [
            m.group(2).strip()
            for m in CLAUSE_PATTERN.finditer(sub_text)
        ]
        sub_sections.append(SubSection(
            number=match.group(1),
            text=sub_text,
            clauses=clauses
        ))

    return sub_sections


# ──────────────────────────────────────────────────────────────────────────────
# Cross-reference extractor
# ──────────────────────────────────────────────────────────────────────────────

def extract_cross_references(text: str) -> list[str]:
    """
    Finds all section numbers referenced within a section's text.
    Returns deduplicated list of referenced section numbers.
    """
    refs = set()
    for match in CROSS_REF_PATTERN.finditer(text):
        refs.add(match.group(1).strip())
    return sorted(refs)


# ──────────────────────────────────────────────────────────────────────────────
# Legal keyword extractor
# ──────────────────────────────────────────────────────────────────────────────

LEGAL_KEYWORDS = [
    "murder", "culpable homicide", "assault", "robbery", "dacoity",
    "theft", "extortion", "cheating", "fraud", "forgery", "abetment",
    "conspiracy", "attempt", "kidnapping", "abduction", "rape",
    "grievous hurt", "wrongful confinement", "wrongful restraint",
    "criminal breach of trust", "misappropriation", "defamation",
    "punishment", "imprisonment", "fine", "death penalty", "life imprisonment",
    "cognizable", "non-cognizable", "bailable", "non-bailable",
    "intention", "knowledge", "voluntarily", "negligently", "fraudulently",
    "dishonestly", "maliciously", "computer", "electronic", "cyber",
    "data", "identity", "impersonation", "corruption", "bribery",
]

def extract_keywords(text: str) -> list[str]:
    """Extracts legal keywords present in section text."""
    text_lower = text.lower()
    return [kw for kw in LEGAL_KEYWORDS if kw in text_lower]


# ──────────────────────────────────────────────────────────────────────────────
# Token count estimator
# ──────────────────────────────────────────────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English legal text."""
    return len(text) // 4


# ──────────────────────────────────────────────────────────────────────────────
# Main structure detector
# ──────────────────────────────────────────────────────────────────────────────

def detect_structure(
    full_text: str,
    act_name: str,
    act_short: str,
    act_year: str,
    page_map: dict[int, int] | None = None
) -> list[LegalSection]:
    """
    Master function. Takes full document text and returns a list
    of LegalSection objects ready for chunking and indexing.

    Args:
        full_text: Complete document text (all pages joined)
        act_name: Full name e.g. "Indian Penal Code 1860"
        act_short: Short code e.g. "IPC"
        act_year: Year string e.g. "1860"
        page_map: Optional dict mapping char_pos → page_num for citations

    Returns:
        List of LegalSection objects
    """
    logger.info(f"Detecting structure for {act_short} ({act_year})")

    # Step 1: Detect chapters
    chapters = detect_chapters(full_text)

    # Step 2: Detect sections
    raw_sections = detect_sections(full_text)

    if not raw_sections:
        logger.error("No sections detected. Check PDF text quality and section patterns.")
        return []

    # Step 3: Assign chapters
    assign_chapters_to_sections(raw_sections, chapters)

    # Step 4: Build LegalSection objects
    legal_sections = []

    for raw in raw_sections:
        section_id = f"{act_short}_{act_year}_{raw.section_num}"

        # Parse sub-sections
        sub_sections = parse_sub_sections(raw.text)

        # Extract cross-references (exclude self-reference)
        cross_refs = [
            ref for ref in extract_cross_references(raw.text)
            if ref != raw.section_num
        ]

        # Extract keywords
        keywords = extract_keywords(raw.text)

        # Detect special clauses
        has_proviso = bool(PROVISO_PATTERN.search(raw.text))
        has_exception = bool(EXCEPTION_PATTERN.search(raw.text))
        has_illustration = bool(ILLUSTRATION_PATTERN.search(raw.text))
        has_explanation = bool(EXPLANATION_PATTERN.search(raw.text))

        # Page reference (approximate if no page_map)
        page_start = 0
        if page_map:
            # Find the closest page boundary before this section's char_start
            page_start = 1
            for char_pos, page_num in sorted(page_map.items()):
                if char_pos <= raw.char_start:
                    page_start = page_num

        section = LegalSection(
            section_id=section_id,
            act_name=act_name,
            act_short=act_short,
            act_year=act_year,
            chapter_num=raw.chapter_num,
            chapter_title=raw.chapter_title,
            section_num=raw.section_num,
            section_title=raw.section_title,
            full_text=raw.text,
            sub_sections=sub_sections,
            cross_references=cross_refs,
            keywords=keywords,
            has_proviso=has_proviso,
            has_exception=has_exception,
            has_illustration=has_illustration,
            has_explanation=has_explanation,
            page_start=page_start,
            page_end=page_start,
            token_count=estimate_tokens(raw.text)
        )
        legal_sections.append(section)

    logger.info(
        f"Structure detection complete: {len(legal_sections)} sections, "
        f"{len(chapters)} chapters detected."
    )
    return legal_sections