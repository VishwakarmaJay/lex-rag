"""
LexRAG - IRAC Generator (Sprint 4)
Produces structured legal analysis in IRAC format from retrieved sections.

IRAC = Issue → Rule → Application → Conclusion

This is the generation layer — it takes:
  - The user's query
  - The extracted fact pattern (from fact_extractor.py)
  - The retrieved and re-ranked sections (from retrieval/pipeline.py)
  - The LLM client (from llm_client.py)

And produces a structured IracResponse with:
  - Issue:       The precise legal question
  - Rule:        The applicable sections with their text
  - Application: How each law applies to the specific facts
  - Conclusion:  Likely outcome, punishment range, what must be proved
  - Warning:     Related sections to check, exceptions, provisos
  - Citation:    Source references for every section cited
  - Confidence:  Verified HIGH / MEDIUM / LOW
"""

import re
from dataclasses import dataclass, field
from loguru import logger

from reasoning.fact_extractor import FactPattern, QueryIntent
from reasoning.llm_client import BaseLLMClient, FakeLLMClient
from reasoning.hallucination_guard import verify_output, format_confidence_badge
from retrieval.merger import RetrievalResult


# ── Output data class ─────────────────────────────────────────────────────────

@dataclass
class IracResponse:
    """
    Complete IRAC analysis output.
    Every field has a default so partial responses are always valid.
    """
    # IRAC components (parsed from LLM output)
    issue: str = ""
    rule: str = ""
    application: str = ""
    conclusion: str = ""
    warning: str = ""

    # Source citations
    citations: list[str] = field(default_factory=list)

    # Verified section numbers
    verified_sections: list[str] = field(default_factory=list)
    unverified_sections: list[str] = field(default_factory=list)

    # Confidence
    confidence: str = "low"
    confidence_reason: str = ""
    confidence_badge: str = ""

    # Raw LLM output (for debugging)
    raw_output: str = ""

    # Query echo
    original_query: str = ""
    fact_pattern_summary: str = ""

    # Disclaimer (always shown)
    disclaimer: str = (
        "⚖️  DISCLAIMER: This is AI-assisted legal information, not legal advice. "
        "LexRAG may make errors. Always consult a qualified advocate before taking "
        "any legal action. Do not rely on this analysis for court proceedings."
    )

    def to_display_dict(self) -> dict:
        """Returns a clean dict for UI display."""
        return {
            "issue": self.issue,
            "rule": self.rule,
            "application": self.application,
            "conclusion": self.conclusion,
            "warning": self.warning,
            "citations": self.citations,
            "confidence": self.confidence,
            "confidence_badge": self.confidence_badge,
            "confidence_reason": self.confidence_reason,
            "disclaimer": self.disclaimer,
        }


# ── Prompt builder ─────────────────────────────────────────────────────────────

IRAC_SYSTEM_PROMPT = """You are LexRAG, an expert Indian legal research assistant.
Your job is to analyze a user's legal situation and produce a structured IRAC analysis.

STRICT RULES:
1. ONLY cite sections that appear in the CONTEXT PROVIDED BELOW.
   NEVER invent or assume section numbers. If a section is not in the context, do not cite it.
2. Always structure your response EXACTLY as shown — using the headers:
   **ISSUE**, **RULE**, **APPLICATION**, **CONCLUSION**, **WARNING**
3. Under RULE: quote the section number and its title from the context.
4. Under APPLICATION: explain element-by-element how each section applies to the facts.
5. Under CONCLUSION: state the punishment range and what the prosecution must prove.
6. Under WARNING: mention related sections, exceptions, or provisos if any.
7. End with the disclaimer exactly as written.
8. Be precise, factual, and grounded. Do not speculate beyond the provided context."""


def _build_context_block(results: list[RetrievalResult]) -> str:
    """Formats retrieved sections as a numbered context block for the LLM."""
    if not results:
        return "No relevant sections found in the uploaded legal document."

    lines = ["=== RETRIEVED LEGAL SECTIONS (use ONLY these) ===\n"]
    for i, r in enumerate(results, 1):
        cross_refs = ""
        if r.cross_references:
            cross_refs = f"\n   Cross-references: Section {', '.join(r.cross_references)}"

        exception_flag = ""
        if r.has_exception:
            exception_flag = "\n   ⚠️  This section contains EXCEPTIONS — check carefully"
        if r.has_proviso:
            exception_flag += "\n   ⚠️  This section contains a PROVISO"

        tag = "[CROSS-REFERENCE]" if r.is_cross_reference else f"[Result {i}]"

        lines.append(
            f"{tag} {r.get_citation()}\n"
            f"   {r.document[:800]}"
            f"{cross_refs}"
            f"{exception_flag}\n"
        )

    return "\n".join(lines)


def _build_user_prompt(
    query: str,
    fact_pattern: FactPattern,
    context_block: str
) -> str:
    """Builds the full user prompt for IRAC generation."""
    fact_summary = fact_pattern.to_retrieval_context()

    return f"""USER QUERY: {query}

EXTRACTED FACTS:
{fact_summary}

{context_block}

Based on the above context ONLY, produce a complete IRAC analysis.
Remember: cite ONLY sections that appear in the context above.

**ISSUE**
[State the precise legal question raised by the facts]

**RULE**
[List the applicable sections from the context with their titles]

**APPLICATION**
[Explain element-by-element how each section applies to the specific facts]

**CONCLUSION**
[State the likely outcome, punishment range, and what must be proved]

**WARNING**
[Note any exceptions, provisos, related sections, or important caveats]

*Disclaimer: This is AI-assisted legal analysis, not legal advice.
Consult a qualified advocate for decisions affecting your legal rights.*"""


# ── IRAC parser ───────────────────────────────────────────────────────────────

def _parse_irac_output(raw: str) -> dict[str, str]:
    """
    Parses LLM output into IRAC components.
    Handles both bold (**SECTION**) and plain (SECTION) headers.
    """
    sections = {}
    headers = ["ISSUE", "RULE", "APPLICATION", "CONCLUSION", "WARNING"]

    # Build a regex that finds each header and captures text until next header
    pattern = re.compile(
        r'\*?\*?(' + '|'.join(headers) + r')\*?\*?\s*\n(.*?)(?=\*?\*?(?:' +
        '|'.join(headers) + r')\*?\*?\s*\n|\Z)',
        re.IGNORECASE | re.DOTALL
    )

    for match in pattern.finditer(raw):
        key = match.group(1).upper()
        value = match.group(2).strip()
        sections[key] = value

    return sections


# ── Main generator ─────────────────────────────────────────────────────────────

def generate_irac(
    query: str,
    fact_pattern: FactPattern,
    results: list[RetrievalResult],
    llm_client: BaseLLMClient | None = None,
    max_context_sections: int = 5
) -> IracResponse:
    """
    Main IRAC generation function.

    Args:
        query: Original user query
        fact_pattern: Extracted fact pattern from fact_extractor
        results: Retrieved and re-ranked sections from retrieval pipeline
        llm_client: LLM client to use (defaults to FakeLLMClient)
        max_context_sections: Max sections to include in LLM context

    Returns:
        IracResponse with full IRAC analysis
    """
    if llm_client is None:
        llm_client = FakeLLMClient()
        logger.info("Using FakeLLMClient for IRAC generation")

    # ── Build context ─────────────────────────────────────────────────────
    # Limit context to avoid exceeding LLM context window
    context_results = results[:max_context_sections]
    context_block = _build_context_block(context_results)

    # Collect verified section numbers from context
    retrieved_section_nums = [r.section_num for r in context_results]

    # Build citations list
    citations = [r.get_citation() for r in context_results if not r.is_cross_reference]

    logger.info(
        f"Generating IRAC: {len(context_results)} sections in context, "
        f"query_intent={fact_pattern.query_intent.value}"
    )

    # ── Call LLM ──────────────────────────────────────────────────────────
    user_prompt = _build_user_prompt(query, fact_pattern, context_block)

    try:
        raw_output = llm_client.complete(user_prompt, IRAC_SYSTEM_PROMPT)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raw_output = (
            f"**ISSUE**\nUnable to generate analysis due to LLM error: {e}\n\n"
            f"**RULE**\nPlease ensure Ollama is running or GROQ_API_KEY is set.\n\n"
            f"**APPLICATION**\nN/A\n\n**CONCLUSION**\nN/A\n\n**WARNING**\nN/A"
        )

    # ── Parse IRAC components ─────────────────────────────────────────────
    parsed = _parse_irac_output(raw_output)

    # ── Hallucination check ───────────────────────────────────────────────
    is_specific = fact_pattern.query_intent == QueryIntent.SECTION_LOOKUP
    verification = verify_output(
        llm_output=raw_output,
        retrieved_section_nums=retrieved_section_nums,
        query_was_specific=is_specific
    )

    # ── Build response ────────────────────────────────────────────────────
    response = IracResponse(
        issue=parsed.get("ISSUE", ""),
        rule=parsed.get("RULE", ""),
        application=parsed.get("APPLICATION", ""),
        conclusion=parsed.get("CONCLUSION", ""),
        warning=parsed.get("WARNING", ""),
        citations=citations,
        verified_sections=verification.verified_sections,
        unverified_sections=verification.unverified_sections,
        confidence=verification.confidence,
        confidence_reason=verification.confidence_reason,
        confidence_badge=format_confidence_badge(verification.confidence),
        raw_output=verification.clean_output,
        original_query=query,
        fact_pattern_summary=fact_pattern.to_retrieval_context()
    )

    logger.info(
        f"IRAC generation complete: confidence={response.confidence}, "
        f"verified={response.verified_sections}, "
        f"unverified={response.unverified_sections}"
    )
    return response