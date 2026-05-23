"""
LexRAG - Hallucination Guard (Sprint 4)
Verifies every section number cited in LLM output against the retrieved chunks.

This is the most critical safety layer in LexRAG.

The problem:
- LLMs confidently cite section numbers that do not exist
- "Section 302A" sounds plausible but may not exist in the act
- In a legal context, a wrong citation = wrong advice = real harm

The solution:
- After generation, extract every section number from the output
- Cross-check each against the set of sections actually retrieved
- Flag or remove any section number not in the verified set
- Assign a confidence level to the entire response

Confidence levels:
- HIGH:   All cited sections verified + query was specific
- MEDIUM: All cited sections verified + some elements inferred
- LOW:    Any unverified section, or query was too vague
"""

import re
from dataclasses import dataclass, field
from loguru import logger


# Pattern to find section references in generated text
# Matches: "Section 302", "section 66D", "S. 420", "under section 2(b)"
SECTION_IN_OUTPUT_PATTERN = re.compile(
    r'\b(?:Section|Sec\.?|S\.)\s+(\d+[A-Za-z]?)(?:\s*\(\d+\))?',
    re.IGNORECASE
)


@dataclass
class VerificationResult:
    """Result of hallucination check on one LLM response."""
    verified_sections: list[str] = field(default_factory=list)    # Found in retrieved set
    unverified_sections: list[str] = field(default_factory=list)  # NOT in retrieved set
    confidence: str = "low"                                        # high / medium / low
    confidence_reason: str = ""
    clean_output: str = ""                                         # Output after flagging
    is_safe: bool = False                                          # True if all verified


def extract_section_numbers_from_text(text: str) -> list[str]:
    """
    Extracts all section numbers mentioned in a text string.
    e.g. "Section 302 and Section 66D apply here" → ["302", "66D"]
    """
    matches = SECTION_IN_OUTPUT_PATTERN.findall(text)
    # Deduplicate while preserving order
    seen = set()
    result = []
    for m in matches:
        if m not in seen:
            seen.add(m)
            result.append(m)
    return result


def verify_output(
    llm_output: str,
    retrieved_section_nums: list[str],
    query_was_specific: bool = False
) -> VerificationResult:
    """
    Verifies all section numbers in LLM output against retrieved sections.

    Args:
        llm_output: Raw text from LLM
        retrieved_section_nums: Section numbers from the retrieved chunks
        query_was_specific: True if user asked for a specific section

    Returns:
        VerificationResult with verified/unverified lists and confidence
    """
    cited = extract_section_numbers_from_text(llm_output)
    retrieved_set = set(str(s).strip() for s in retrieved_section_nums)

    verified = []
    unverified = []

    for section_num in cited:
        if section_num in retrieved_set:
            verified.append(section_num)
        else:
            unverified.append(section_num)
            logger.warning(
                f"Hallucination detected: Section {section_num} cited in output "
                f"but not in retrieved set {sorted(retrieved_set)}"
            )

    # Build clean output — flag unverified sections
    clean_output = llm_output
    for bad_section in unverified:
        clean_output = re.sub(
            rf'\bSection\s+{re.escape(bad_section)}\b',
            f'[UNVERIFIED: Section {bad_section}]',
            clean_output,
            flags=re.IGNORECASE
        )

    # Assign confidence
    if unverified:
        confidence = "low"
        reason = (
            f"Unverified section(s) detected: {', '.join(unverified)}. "
            f"These sections were not in the retrieved context."
        )
    elif not cited:
        confidence = "medium"
        reason = "No specific sections cited — analysis is general."
    elif query_was_specific and verified:
        confidence = "high"
        reason = f"All {len(verified)} cited sections verified against retrieved context."
    else:
        confidence = "medium"
        reason = f"All {len(verified)} cited sections verified. Some analysis may be inferred."

    is_safe = len(unverified) == 0

    result = VerificationResult(
        verified_sections=verified,
        unverified_sections=unverified,
        confidence=confidence,
        confidence_reason=reason,
        clean_output=clean_output,
        is_safe=is_safe
    )

    logger.info(
        f"Hallucination check: {len(verified)} verified, "
        f"{len(unverified)} unverified | confidence={confidence}"
    )
    return result


def format_confidence_badge(confidence: str) -> str:
    """Returns a formatted confidence indicator for display."""
    badges = {
        "high":   "✅ HIGH CONFIDENCE",
        "medium": "⚠️  MEDIUM CONFIDENCE",
        "low":    "🔴 LOW CONFIDENCE — verify with a lawyer",
    }
    return badges.get(confidence, "❓ UNKNOWN")