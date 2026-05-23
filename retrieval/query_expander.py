"""
LexRAG - Query Expander (Sprint 3)
Expands plain language user queries with legal synonyms before retrieval.

Why this is needed:
- User says "beat up" → law says "voluntarily causes grievous hurt"
- User says "steal" → law says "dishonestly takes moveable property"
- Without expansion, BM25 finds nothing (no keyword match)
- With expansion, both semantic AND BM25 retrieve the right sections

Two expansion strategies:
1. Dictionary-based: fast, deterministic, covers common terms
2. LLM-based: slower, handles novel queries (Sprint 4)

This module handles strategy 1 only.
"""

import re
from loguru import logger


# ── Legal synonym dictionary ──────────────────────────────────────────────────
# Maps plain language terms → legal terms used in Indian law
# Keys are lowercase plain terms, values are lists of legal equivalents

LEGAL_SYNONYMS: dict[str, list[str]] = {
    # Violence / physical harm
    "beat up":          ["assault", "grievous hurt", "criminal force", "hurt"],
    "hit":              ["assault", "hurt", "criminal force", "voluntarily causes"],
    "attack":           ["assault", "criminal force", "grievous hurt"],
    "injure":           ["hurt", "grievous hurt", "bodily harm"],
    "wound":            ["grievous hurt", "hurt", "dangerous weapon"],
    "kill":             ["murder", "culpable homicide", "death"],
    "murder":           ["murder", "culpable homicide", "section 300", "section 302"],
    "rape":             ["sexual assault", "section 376", "rape"],
    "kidnap":           ["kidnapping", "abduction", "section 359", "section 363"],

    # Property / financial crimes
    "steal":            ["theft", "robbery", "dishonestly takes", "moveable property"],
    "theft":            ["theft", "section 378", "dishonestly", "moveable property"],
    "rob":              ["robbery", "extortion", "section 390", "section 392"],
    "cheat":            ["cheating", "fraud", "dishonestly induces", "section 420"],
    "fraud":            ["cheating", "fraudulently", "dishonestly", "section 420"],
    "online fraud":     ["cheating", "IT Act", "section 66D", "impersonation", "cyber"],
    "scam":             ["cheating", "fraud", "dishonestly induces"],
    "bribe":            ["corruption", "gratification", "Prevention of Corruption Act"],
    "corruption":       ["gratification", "public servant", "Prevention of Corruption"],
    "blackmail":        ["extortion", "section 383", "wrongful intimidation"],
    "forgery":          ["forgery", "section 463", "false document"],

    # Cyber crimes
    "hacking":          ["unauthorized access", "IT Act", "section 66", "computer"],
    "hack":             ["unauthorized access", "IT Act", "section 66", "computer resource"],
    "cyber crime":      ["IT Act", "section 66", "computer", "electronic"],
    "identity theft":   ["impersonation", "section 66C", "IT Act", "identity"],
    "online harassment":["IT Act", "section 66A", "defamation", "offensive message"],
    # Bridge everyday online-fraud language → IT Act + personation sections
    "online":           ["IT Act", "computer resource", "electronic", "cyber", "section 66"],
    "internet":         ["IT Act", "computer resource", "electronic", "cyber"],
    "impersonate":      ["personation", "cheating by personation", "section 416",
                          "section 419", "section 66D", "identity theft"],
    "impersonating":    ["personation", "cheating by personation", "section 416",
                          "section 419", "section 66D"],
    "pretend":          ["personation", "cheating by personation", "section 416",
                          "section 419", "section 66D"],
    "fake account":     ["impersonation", "identity theft", "section 66C", "section 66D"],
    "fake profile":     ["impersonation", "identity theft", "section 66C", "section 66D"],
    "phishing":         ["cheating", "section 66D", "identity theft", "impersonation"],
    "otp":              ["cheating", "section 66D", "identity theft", "computer resource"],
    "password":         ["identity theft", "section 66C", "computer resource", "unauthorized access"],
    "bank official":    ["personation", "cheating by personation", "section 419", "section 66D"],

    # Criminal procedure
    "arrest":           ["arrest", "cognizable", "warrant", "section 41 CrPC"],
    "bail":             ["bail", "bailable", "non-bailable", "section 436 CrPC"],
    "fir":              ["first information report", "section 154 CrPC", "cognizable"],
    "complaint":        ["first information report", "complaint", "magistrate"],

    # General intent words
    "on purpose":       ["intentionally", "voluntarily", "with intention"],
    "accidentally":     ["negligently", "rashly", "without intention"],
    "threaten":         ["criminal intimidation", "section 503", "threat"],
    "stalk":            ["stalking", "section 354D", "follow"],
    "harass":           ["harassment", "criminal intimidation", "section 354"],
    "defame":           ["defamation", "section 499", "section 500", "reputation"],
    "trespass":         ["criminal trespass", "section 441", "property"],
    "riot":             ["rioting", "section 146", "unlawful assembly"],
    "drunk driving":    ["rash driving", "section 279", "Motor Vehicles Act"],
}

# Section number pattern — if user mentions a section number, extract it
# Matches: "section 302", "sections 302 and 300", "sec. 66D", "s. 420"
SECTION_NUMBER_PATTERN = re.compile(
    r'\b(?:sections?|sec\.?|s\.)\s*(\d+[A-Za-z]?)\b',
    re.IGNORECASE
)


def expand_query(query: str) -> tuple[str, list[str]]:
    """
    Expands a plain language query with legal synonyms.

    Args:
        query: Original user query

    Returns:
        Tuple of (expanded_query, expansion_terms_added)
        - expanded_query: Original query + legal synonym terms appended
        - expansion_terms_added: List of terms that were added
    """
    query_lower = query.lower()
    expansions_added = []

    # Check each synonym entry using word-boundary aware matching
    # so "beat up" matches "beat me up" and "beat him up" etc.
    for plain_term, legal_terms in LEGAL_SYNONYMS.items():
        # Build a flexible pattern: words of the term can have other words between them
        # For single words: exact word match
        # For multi-word phrases: check all words present in order (flexible)
        term_words = plain_term.split()
        if len(term_words) == 1:
            # Allow common inflections so "cheat" matches "cheated"/"cheating"/"cheats".
            pattern = r'\b' + re.escape(plain_term) + r'(?:s|es|ed|ing|d)?\b'
        else:
            # Multi-word: check each word present in query
            pattern = r'\b' + r'\b.*?\b'.join(re.escape(w) for w in term_words) + r'\b'

        if re.search(pattern, query_lower, re.IGNORECASE):
            for term in legal_terms:
                if term.lower() not in query_lower:
                    expansions_added.append(term)

    # Also extract any explicit section numbers mentioned
    section_refs = SECTION_NUMBER_PATTERN.findall(query)
    if section_refs:
        logger.debug(f"Query contains section references: {section_refs}")

    if expansions_added:
        expanded = query + " " + " ".join(expansions_added)
        logger.info(
            f"Query expanded: added {len(expansions_added)} legal terms: "
            f"{expansions_added[:5]}{'...' if len(expansions_added) > 5 else ''}"
        )
    else:
        expanded = query
        logger.debug("No query expansion applied — query already uses legal terms")

    return expanded, expansions_added


def extract_section_references(query: str) -> list[str]:
    """
    Extracts explicit section number references from a query.
    Handles: "section 302", "sections 302 and 300", "sec. 66D"
    Also catches bare numbers that follow "and" after a section keyword.
    e.g. "sections 302 and 300 both apply" → ["302", "300"]
    """
    # First pass: standard pattern (section/sec/s followed by number)
    refs = SECTION_NUMBER_PATTERN.findall(query)

    # Second pass: if a section keyword was found, also grab bare numbers
    # that follow "and/or" nearby (common in legal queries)
    if refs:
        extra = re.findall(r'\band\s+(\d+[A-Za-z]?)\b', query, re.IGNORECASE)
        extra += re.findall(r'\bor\s+(\d+[A-Za-z]?)\b', query, re.IGNORECASE)
        for e in extra:
            if e not in refs:
                refs.append(e)

    return refs


def is_legal_query(query: str) -> bool:
    """
    Quick heuristic: does this query already contain legal terminology?
    Used to decide whether expansion is needed.
    """
    legal_indicators = [
        "section", "ipc", "crpc", "act", "punishment", "offence", "cognizable",
        "bailable", "imprisonment", "fine", "culpable", "dishonestly", "voluntarily",
        "grievous", "abetment", "conspiracy", "section"
    ]
    query_lower = query.lower()
    return any(indicator in query_lower for indicator in legal_indicators)