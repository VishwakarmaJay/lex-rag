"""
LexRAG - Legal Data Models
Defines the core data structures used throughout the ingestion pipeline.
"""

from typing import Optional
from pydantic import BaseModel, Field


class SubSection(BaseModel):
    """Represents a numbered sub-section within a section e.g. (1), (2)"""
    number: str                          # "1", "2", "a", "b"
    text: str                            # Full sub-section text
    clauses: list[str] = Field(default_factory=list)  # (a), (b), (c) clauses inside


class LegalSection(BaseModel):
    """
    Core data unit in LexRAG. Represents one complete legal provision.
    Every chunk in the vector DB maps to one LegalSection.
    """
    # Identity
    section_id: str                      # Unique ID: "IPC_1860_302"
    act_name: str                        # "Indian Penal Code 1860"
    act_short: str                       # "IPC"
    act_year: str                        # "1860"

    # Hierarchy
    chapter_num: str                     # "XVI"
    chapter_title: str                   # "Of Offences Affecting the Human Body"

    # Section content
    section_num: str                     # "302", "66D", "2"
    section_title: str                   # "Punishment for murder"
    full_text: str                       # Complete section text including sub-sections
    sub_sections: list[SubSection] = Field(default_factory=list)

    # Legal metadata
    cross_references: list[str] = Field(default_factory=list)   # ["300", "303"]
    keywords: list[str] = Field(default_factory=list)           # extracted legal terms
    has_exception: bool = False          # True if section contains an Exception clause
    has_proviso: bool = False            # True if section contains a Proviso
    has_illustration: bool = False       # True if section contains an Illustration
    has_explanation: bool = False        # True if section contains an Explanation

    # Source reference
    page_start: int = 0                  # Page number in source PDF
    page_end: int = 0
    token_count: int = 0                 # Approximate token count of full_text

    def get_chunk_text(self) -> str:
        """
        Returns the text to be embedded. Prepends section identity
        so the embedding captures the section number and title as context.
        """
        return (
            f"[{self.act_short} Section {self.section_num}] "
            f"{self.section_title}\n\n"
            f"{self.full_text}"
        )

    def get_citation(self) -> str:
        """Returns a formatted citation string for output."""
        return (
            f"Section {self.section_num}, {self.act_name}, "
            f"Chapter {self.chapter_num}, Page {self.page_start}"
        )


class ActMetadata(BaseModel):
    """Metadata about a fully parsed act."""
    act_name: str
    act_short: str
    act_year: str
    total_sections: int
    total_chapters: int
    source_pdf: str
    total_pages: int
    pdf_type: str                        # "digital" or "scanned"
    parse_status: str = "success"        # "success" | "partial" | "failed"
    parse_notes: str = ""                # Any warnings during parsing


class ParsedAct(BaseModel):
    """Complete output of the ingestion pipeline for one act."""
    metadata: ActMetadata
    sections: list[LegalSection]

    def get_section_by_num(self, section_num: str) -> Optional[LegalSection]:
        """Lookup a section by its number string."""
        for s in self.sections:
            if s.section_num.strip() == section_num.strip():
                return s
        return None