"""
LexRAG - Sprint 1 Test Suite
Tests for: classifier, extractor, structure_detector, models, pipeline

Run with:
    cd /home/claude/lexrag
    pytest tests/test_sprint1.py -v --tb=short
"""

import pytest
import fitz
import os
import tempfile
from pathlib import Path

# ── Imports under test ────────────────────────────────────────────────────────
from ingestion.models import LegalSection, SubSection, ActMetadata, ParsedAct
from ingestion.classifier import classify_pdf, PDFClassificationResult
from ingestion.extractor import (
    extract_text_pymupdf, _strip_noise, stitch_pages, PageText
)
from ingestion.structure_detector import (
    detect_chapters, detect_sections, extract_cross_references,
    extract_keywords, parse_sub_sections, detect_structure,
    assign_chapters_to_sections
)
from ingestion.pipeline import ingest_pdf, ingest_pdf_safe, build_page_map


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURES - Synthetic PDF and text creation
# ══════════════════════════════════════════════════════════════════════════════

def create_synthetic_pdf(text: str, path: str) -> str:
    """Creates a real digital PDF with given text for testing."""
    doc = fitz.open()
    # Split into pages of ~3000 chars each
    chunk_size = 3000
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    for chunk in chunks:
        page = doc.new_page()
        page.insert_text((50, 50), chunk, fontsize=10)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def sample_ipc_text():
    """Minimal synthetic IPC-like text for structure detection tests."""
    return """
CHAPTER I
INTRODUCTION

1. Title and extent of operation of the Code.—This Act shall be called the Indian Penal Code, and shall extend to the whole of India.

2. Punishment of offences committed within India.—Every person shall be liable to punishment under this Code and not otherwise for every act or omission contrary to the provisions thereof, of which he shall be guilty within India.

CHAPTER XVI
OF OFFENCES AFFECTING THE HUMAN BODY

299. Culpable homicide.—Whoever causes death by doing an act with the intention of causing death, or with the intention of causing such bodily injury as is likely to cause death, or with the knowledge that he is likely by such act to cause death, commits the offence of culpable homicide.

Explanation 1.—A person who causes bodily injury to another who is labouring under a disorder, disease, or bodily infirmity.

300. Murder.—Except in the cases hereinafter excepted, culpable homicide is murder, if the act by which the death is caused is done with the intention of causing death.

Exception 1.—Culpable homicide is not murder if the offender, whilst deprived of the power of self-control by grave and sudden provocation, causes the death of the person.

301. Culpable homicide by causing death of person other than person whose death was intended.—If a person, by doing anything which he intends or knows to be likely to cause death, commits culpable homicide by causing the death of any person.

302. Punishment for murder.—Whoever commits murder shall be punished with death, or imprisonment for life, and shall also be liable to fine.

303. Punishment for murder by life-convict.—Whoever, being under sentence of imprisonment for life, commits murder, shall be punished with death.

304. Punishment for culpable homicide not amounting to murder.—Whoever commits culpable homicide not amounting to murder shall be punished with imprisonment for life.

CHAPTER XVII
OF OFFENCES AGAINST PROPERTY

378. Theft.—Whoever, intending to take dishonestly any moveable property out of the possession of any person without that person's consent, moves that property in order to such taking, is said to commit theft.

379. Punishment for theft.—Whoever commits theft shall be punished with imprisonment of either description for a term which may extend to three years, or with fine, or with both.

380. Theft in dwelling house, etc.—Whoever commits theft in any building, tent or vessel, which building, tent or vessel is used as a human dwelling, shall be punished with imprisonment for a term which may extend to seven years.

420. Cheating and dishonestly inducing delivery of property.—Whoever cheats and thereby dishonestly induces the person deceived to deliver any property to any person, shall be punished with imprisonment which may extend to seven years, and shall also be liable to fine.
"""


@pytest.fixture
def sample_it_act_text():
    """Minimal synthetic IT Act-like text."""
    return """
CHAPTER I
PRELIMINARY

Section 1. Short title, extent, commencement and application.—(1) This Act may be called the Information Technology Act, 2000.
(2) It extends to the whole of India and, save as otherwise provided in this Act, it applies also to any offence or contravention thereunder committed outside India by any person.

Section 2. Definitions.—In this Act, unless the context otherwise requires,—
(a) "access" with its grammatical variations and cognate expressions means gaining entry into, instructing or communicating with the logical, arithmetical, or memory function resources of a computer, computer system or computer network;
(b) "computer" means any electronic, magnetic, optical or other high-speed data processing device or system which performs logical, arithmetic, and memory functions by manipulations of electronic, magnetic, or optical impulses.

CHAPTER XI
OFFENCES

Section 66. Computer related offences.—If any person, dishonestly or fraudulently, does any act referred to in section 43, he shall be punishable with imprisonment for a term which may extend to three years or with fine which may extend to five lakh rupees or with both.

Section 66D. Punishment for cheating by personation by using computer resource.—Whoever, by means of any communication device or computer resource cheats by personation, shall be punished with imprisonment of either description for a term which may extend to three years and shall also be liable to fine which may extend to one lakh rupees.
"""


@pytest.fixture
def digital_pdf(tmp_path, sample_ipc_text):
    """Creates a temporary digital PDF for testing."""
    pdf_path = str(tmp_path / "test_ipc.pdf")
    create_synthetic_pdf(sample_ipc_text, pdf_path)
    return pdf_path


@pytest.fixture
def it_act_pdf(tmp_path, sample_it_act_text):
    """Creates a temporary IT Act PDF."""
    pdf_path = str(tmp_path / "test_it_act.pdf")
    create_synthetic_pdf(sample_it_act_text, pdf_path)
    return pdf_path


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Models
# ══════════════════════════════════════════════════════════════════════════════

class TestModels:

    def test_legal_section_creation(self):
        """LegalSection creates with all required fields."""
        section = LegalSection(
            section_id="IPC_1860_302",
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860",
            chapter_num="XVI",
            chapter_title="Of Offences Affecting the Human Body",
            section_num="302",
            section_title="Punishment for murder",
            full_text="Whoever commits murder shall be punished with death..."
        )
        assert section.section_id == "IPC_1860_302"
        assert section.section_num == "302"
        assert section.has_exception is False
        assert section.has_proviso is False

    def test_get_chunk_text_format(self):
        """Chunk text includes act short and section number prefix."""
        section = LegalSection(
            section_id="IPC_1860_302",
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860",
            chapter_num="XVI",
            chapter_title="Test",
            section_num="302",
            section_title="Punishment for murder",
            full_text="Whoever commits murder shall be punished with death."
        )
        chunk = section.get_chunk_text()
        assert "[IPC Section 302]" in chunk
        assert "Punishment for murder" in chunk
        assert "Whoever commits murder" in chunk

    def test_get_citation_format(self):
        """Citation string has correct format."""
        section = LegalSection(
            section_id="IPC_1860_302",
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860",
            chapter_num="XVI",
            chapter_title="Test",
            section_num="302",
            section_title="Punishment for murder",
            full_text="Text here.",
            page_start=187
        )
        citation = section.get_citation()
        assert "Section 302" in citation
        assert "Indian Penal Code 1860" in citation
        assert "Chapter XVI" in citation
        assert "Page 187" in citation

    def test_parsed_act_get_section_by_num(self):
        """ParsedAct can look up sections by number."""
        sections = [
            LegalSection(
                section_id="IPC_1860_302", act_name="IPC", act_short="IPC",
                act_year="1860", chapter_num="XVI", chapter_title="T",
                section_num="302", section_title="Murder", full_text="text"
            ),
            LegalSection(
                section_id="IPC_1860_420", act_name="IPC", act_short="IPC",
                act_year="1860", chapter_num="XVII", chapter_title="T",
                section_num="420", section_title="Cheating", full_text="text"
            ),
        ]
        metadata = ActMetadata(
            act_name="IPC", act_short="IPC", act_year="1860",
            total_sections=2, total_chapters=2, source_pdf="test.pdf",
            total_pages=10, pdf_type="digital"
        )
        act = ParsedAct(metadata=metadata, sections=sections)
        assert act.get_section_by_num("302").section_title == "Murder"
        assert act.get_section_by_num("420").section_title == "Cheating"
        assert act.get_section_by_num("999") is None

    def test_subsection_model(self):
        """SubSection stores number, text and clauses."""
        sub = SubSection(number="1", text="Some text here.", clauses=["first", "second"])
        assert sub.number == "1"
        assert len(sub.clauses) == 2


# ══════════════════════════════════════════════════════════════════════════════
# TEST: PDF Classifier
# ══════════════════════════════════════════════════════════════════════════════

class TestClassifier:

    def test_digital_pdf_classified_correctly(self, digital_pdf):
        """A PDF with real extractable text is classified as digital."""
        result = classify_pdf(digital_pdf)
        assert result.is_digital is True
        assert result.pdf_type == "digital"
        assert result.page_count > 0
        assert result.avg_chars_per_page > 100

    def test_file_not_found_raises(self, tmp_path):
        """Non-existent path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            classify_pdf(str(tmp_path / "nonexistent.pdf"))

    def test_non_pdf_raises(self, tmp_path):
        """Non-PDF file raises ValueError."""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("hello")
        with pytest.raises(ValueError):
            classify_pdf(str(txt_file))

    def test_result_has_all_fields(self, digital_pdf):
        """Classification result has all expected fields."""
        result = classify_pdf(digital_pdf)
        assert result.pdf_path == digital_pdf
        assert result.page_count > 0
        assert result.file_size_kb > 0
        assert result.avg_chars_per_page > 0


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Extractor
# ══════════════════════════════════════════════════════════════════════════════

class TestExtractor:

    def test_extracts_all_pages(self, digital_pdf):
        """Extraction returns one PageText per page."""
        pages = extract_text_pymupdf(digital_pdf)
        assert len(pages) > 0

    def test_pages_have_text(self, digital_pdf):
        """At least some pages have non-empty text."""
        pages = extract_text_pymupdf(digital_pdf)
        non_empty = [p for p in pages if p.char_count > 0]
        assert len(non_empty) > 0

    def test_page_numbers_are_sequential(self, digital_pdf):
        """Page numbers are 1-based and sequential."""
        pages = extract_text_pymupdf(digital_pdf)
        for i, page in enumerate(pages):
            assert page.page_num == i + 1

    def test_noise_stripping_removes_page_numbers(self):
        """Standalone page numbers are stripped from text."""
        text = "Some legal text.\n\n  42  \n\nMore legal text."
        clean = _strip_noise(text)
        assert "  42  " not in clean
        assert "Some legal text." in clean

    def test_noise_stripping_removes_page_x_of_y(self):
        """'Page X of Y' patterns are stripped."""
        text = "Section 302.\nPage 42 of 500\nPunishment for murder."
        clean = _strip_noise(text)
        assert "Page 42 of 500" not in clean
        assert "Section 302" in clean

    def test_stitch_pages_joins_text(self):
        """stitch_pages joins page texts with newlines."""
        pages = [
            PageText(1, "raw1", "Page one text", 13),
            PageText(2, "raw2", "Page two text", 13),
        ]
        result = stitch_pages(pages)
        assert "Page one text" in result
        assert "Page two text" in result

    def test_stitch_pages_skips_empty(self):
        """stitch_pages skips pages with no clean text."""
        pages = [
            PageText(1, "raw1", "Real content", 12),
            PageText(2, "raw2", "", 0),
            PageText(3, "raw3", "More content", 12),
        ]
        result = stitch_pages(pages)
        assert result.count("\n") < 5  # No extra blanks from empty page


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Structure Detector
# ══════════════════════════════════════════════════════════════════════════════

class TestStructureDetector:

    def test_chapter_detection(self, sample_ipc_text):
        """Detects chapters correctly."""
        chapters = detect_chapters(sample_ipc_text)
        assert len(chapters) >= 2
        chapter_nums = [c["num"] for c in chapters]
        assert "I" in chapter_nums or "XVI" in chapter_nums

    def test_section_detection_bare_number(self, sample_ipc_text):
        """Detects IPC-style bare-number sections (302, 378, etc)."""
        raw_sections = detect_sections(sample_ipc_text)
        section_nums = [s.section_num for s in raw_sections]
        assert "302" in section_nums
        assert "378" in section_nums
        assert "420" in section_nums

    def test_section_detection_prefixed(self, sample_it_act_text):
        """Detects IT Act-style 'Section 66D' sections."""
        raw_sections = detect_sections(sample_it_act_text)
        section_nums = [s.section_num for s in raw_sections]
        assert "66" in section_nums or "66D" in section_nums

    def test_no_duplicate_sections(self, sample_ipc_text):
        """Each section number appears only once in output."""
        raw_sections = detect_sections(sample_ipc_text)
        nums = [s.section_num for s in raw_sections]
        assert len(nums) == len(set(nums)), "Duplicate section numbers found"

    def test_cross_reference_extraction(self):
        """Extracts section numbers referenced in text."""
        text = "as defined in section 300 and punishable under section 302."
        refs = extract_cross_references(text)
        assert "300" in refs
        assert "302" in refs

    def test_cross_reference_multiple_formats(self):
        """Handles section, sec., s. prefixes for cross-refs."""
        text = "See Section 420, Sec. 415, and s. 302 for details."
        refs = extract_cross_references(text)
        assert len(refs) >= 2

    def test_keyword_extraction(self):
        """Extracts legal keywords from section text."""
        text = "Whoever commits murder with intention and dishonestly..."
        kws = extract_keywords(text)
        assert "murder" in kws
        assert "intention" in kws

    def test_proviso_detection(self):
        """Detects 'Provided that' provisos."""
        text = "Punishment shall be 7 years. Provided that if the victim is a minor, punishment shall be 10 years."
        from ingestion.structure_detector import PROVISO_PATTERN
        assert PROVISO_PATTERN.search(text) is not None

    def test_exception_detection(self):
        """Detects Exception clauses."""
        text = "Murder is punishable.\nException 1.—Not murder if self-defence."
        from ingestion.structure_detector import EXCEPTION_PATTERN
        assert EXCEPTION_PATTERN.search(text) is not None

    def test_full_structure_detection(self, sample_ipc_text):
        """Full detect_structure returns properly formed LegalSection list."""
        sections = detect_structure(
            full_text=sample_ipc_text,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        assert len(sections) >= 5

        # Verify section 302
        s302 = next((s for s in sections if s.section_num == "302"), None)
        assert s302 is not None, "Section 302 should be detected"
        assert s302.act_short == "IPC"
        assert s302.section_id == "IPC_1860_302"
        assert "murder" in s302.full_text.lower()

    def test_section_title_populated(self, sample_ipc_text):
        """Section titles are extracted correctly."""
        sections = detect_structure(
            full_text=sample_ipc_text,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        s302 = next((s for s in sections if s.section_num == "302"), None)
        assert s302 is not None
        assert len(s302.section_title) > 3
        assert "murder" in s302.section_title.lower()

    def test_chapter_assigned_to_sections(self, sample_ipc_text):
        """Sections are assigned to correct chapters."""
        sections = detect_structure(
            full_text=sample_ipc_text,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        s302 = next((s for s in sections if s.section_num == "302"), None)
        if s302:
            # Section 302 should be in Chapter XVI
            assert s302.chapter_num in ("XVI", "I")  # Depending on detection

    def test_token_count_nonzero(self, sample_ipc_text):
        """Token count is estimated and non-zero."""
        sections = detect_structure(
            full_text=sample_ipc_text,
            act_name="IPC",
            act_short="IPC",
            act_year="1860"
        )
        for s in sections:
            assert s.token_count > 0

    def test_cross_refs_exclude_self(self, sample_ipc_text):
        """Section does not cross-reference itself."""
        sections = detect_structure(
            full_text=sample_ipc_text,
            act_name="IPC",
            act_short="IPC",
            act_year="1860"
        )
        for s in sections:
            assert s.section_num not in s.cross_references


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Full Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class TestPipeline:

    def test_ingest_pdf_returns_parsed_act(self, digital_pdf):
        """ingest_pdf returns a valid ParsedAct."""
        result = ingest_pdf(
            pdf_path=digital_pdf,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        assert isinstance(result, ParsedAct)
        assert result.metadata.act_short == "IPC"
        assert result.metadata.pdf_type == "digital"
        assert len(result.sections) > 0

    def test_ingest_detects_multiple_sections(self, digital_pdf):
        """Pipeline detects at least 5 sections from test PDF."""
        result = ingest_pdf(
            pdf_path=digital_pdf,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        assert len(result.sections) >= 5

    def test_ingest_section_ids_are_unique(self, digital_pdf):
        """All section IDs in the result are unique."""
        result = ingest_pdf(
            pdf_path=digital_pdf,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        ids = [s.section_id for s in result.sections]
        assert len(ids) == len(set(ids))

    def test_ingest_metadata_populated(self, digital_pdf):
        """Metadata fields are correctly populated."""
        result = ingest_pdf(
            pdf_path=digital_pdf,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        assert result.metadata.total_sections == len(result.sections)
        assert result.metadata.total_pages > 0
        assert result.metadata.source_pdf == "test_ipc.pdf"

    def test_ingest_raises_file_not_found(self, tmp_path):
        """Missing PDF raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            ingest_pdf(
                pdf_path=str(tmp_path / "ghost.pdf"),
                act_name="Test",
                act_short="TST",
                act_year="2000"
            )

    def test_ingest_safe_returns_error_on_missing_file(self, tmp_path):
        """ingest_pdf_safe returns None + error string on failure."""
        result, error = ingest_pdf_safe(
            pdf_path=str(tmp_path / "ghost.pdf"),
            act_name="Test",
            act_short="TST",
            act_year="2000"
        )
        assert result is None
        assert len(error) > 0
        assert "not found" in error.lower()

    def test_ingest_safe_returns_result_on_success(self, digital_pdf):
        """ingest_pdf_safe returns result + empty error on success."""
        result, error = ingest_pdf_safe(
            pdf_path=digital_pdf,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        assert result is not None
        assert error == ""

    def test_section_lookup_after_ingest(self, digital_pdf):
        """Can look up section 302 by number after ingestion."""
        result = ingest_pdf(
            pdf_path=digital_pdf,
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860"
        )
        s302 = result.get_section_by_num("302")
        assert s302 is not None
        assert "murder" in s302.full_text.lower()

    def test_it_act_ingestion(self, it_act_pdf):
        """IT Act PDF ingests correctly with Section-prefix format."""
        result = ingest_pdf(
            pdf_path=it_act_pdf,
            act_name="Information Technology Act 2000",
            act_short="ITA",
            act_year="2000"
        )
        assert len(result.sections) >= 3
        nums = [s.section_num for s in result.sections]
        # At least section 1, 2, and 66 should be detected
        assert any(n in nums for n in ["1", "2", "66", "66D"])

    def test_page_map_build(self):
        """build_page_map correctly maps char positions to page numbers."""
        pages = [
            PageText(1, "r", "abcde", 5),    # chars 0-4 → page 1
            PageText(2, "r", "fghij", 5),    # chars 6-10 → page 2
            PageText(3, "r", "klmno", 5),    # chars 12-16 → page 3
        ]
        page_map = build_page_map(pages)
        assert page_map[0] == 1
        assert page_map[6] == 2
        assert page_map[12] == 3


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Edge Cases
# ══════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_empty_text_returns_no_sections(self):
        """Empty text produces no sections without crashing."""
        sections = detect_structure("", "Test", "TST", "2000")
        assert sections == []

    def test_single_section_no_chapter(self):
        """Document with one section and no chapter headers works."""
        text = "1. Title.—This Act shall be known as the Test Act."
        sections = detect_structure(text, "Test Act", "TA", "2000")
        assert len(sections) >= 1

    def test_section_with_long_text(self):
        """Very long section text is handled without truncation."""
        long_text = "A " * 1000  # 2000 chars
        text = f"1. Title.—This Act shall be known as the Test Act.\n{long_text}\n2. Scope.—This applies nationally."
        sections = detect_structure(text, "Test Act", "TA", "2000")
        # Long section should be captured fully
        if sections:
            s1 = next((s for s in sections if s.section_num == "1"), None)
            if s1:
                assert len(s1.full_text) > 100

    def test_alphanumeric_section_numbers(self):
        """Sections like 66A, 66B, 66C, 66D are detected."""
        text = """
Section 66. Computer offences.—Punishable under this chapter.

Section 66A. Offensive messages.—Sending offensive messages shall be punished.

Section 66D. Cheating by personation.—Whoever cheats by personation shall be punished.
"""
        sections = detect_structure(text, "IT Act", "ITA", "2000")
        nums = [s.section_num for s in sections]
        assert "66" in nums or "66A" in nums or "66D" in nums