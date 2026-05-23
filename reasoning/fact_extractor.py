"""
LexRAG - Fact Extractor (Sprint 4)
Parses a plain language user query into a structured FactPattern object.

Why this matters:
- "someone beat me up with an iron rod" is not a legal query
- The system needs to understand:
    act_type     = physical_harm
    intent       = voluntary
    parties      = individual → individual
    weapon       = iron rod (dangerous weapon)
    victim_type  = person
- This structured fact pattern drives both retrieval AND IRAC generation

Two modes:
1. Rule-based (fast, deterministic) — pattern matching for common scenarios
2. LLM-based (accurate, slow) — used when rule-based confidence is low

Sprint 4 implements both. Rule-based runs first.
LLM-based is called only when confidence < threshold.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger


# ── Enums ─────────────────────────────────────────────────────────────────────

class ActType(str, Enum):
    PHYSICAL_HARM   = "physical_harm"
    FINANCIAL       = "financial"
    CYBER           = "cyber"
    PROPERTY        = "property"
    AGAINST_STATE   = "against_state"
    SEXUAL          = "sexual"
    FAMILY          = "family"
    DRUGS           = "drugs"
    TRAFFIC         = "traffic"
    UNKNOWN         = "unknown"


class IntentType(str, Enum):
    VOLUNTARY       = "voluntary"
    ACCIDENTAL      = "accidental"
    NEGLIGENT       = "negligent"
    FRAUDULENT      = "fraudulent"
    UNKNOWN         = "unknown"


class QueryIntent(str, Enum):
    OFFENCE_QUERY       = "offence_query"       # What charges apply?
    PUNISHMENT_QUERY    = "punishment_query"     # What is the punishment for X?
    DEFINITION_QUERY    = "definition_query"     # What does X mean in law?
    PROCEDURE_QUERY     = "procedure_query"      # How do I file an FIR?
    RIGHTS_QUERY        = "rights_query"         # What are my rights?
    SECTION_LOOKUP      = "section_lookup"       # What does section 302 say?
    UNKNOWN             = "unknown"


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class FactPattern:
    """
    Structured representation of the facts in a user's query.
    Every field has a default so partial extraction is always valid.
    """
    # What type of legal act is described
    act_type: ActType = ActType.UNKNOWN

    # What was the intent of the accused
    intent: IntentType = IntentType.UNKNOWN

    # Query intent — what is the user asking for
    query_intent: QueryIntent = QueryIntent.UNKNOWN

    # Parties
    accused_type: str = "unknown"       # individual, company, government
    victim_type: str = "unknown"        # person, property, state, child

    # Aggravating factors
    weapon_used: bool = False
    weapon_description: str = ""
    victim_is_minor: bool = False
    public_servant_involved: bool = False
    repeat_offence: bool = False
    organised_group: bool = False

    # Extracted entities
    section_refs: list[str] = field(default_factory=list)   # Explicit section numbers
    keywords_found: list[str] = field(default_factory=list) # Matched legal keywords

    # Confidence score (0.0 - 1.0)
    confidence: float = 0.0

    # Extraction method used
    method: str = "rule_based"

    def is_high_confidence(self) -> bool:
        return self.confidence >= 0.7

    def to_retrieval_context(self) -> str:
        """
        Formats the fact pattern as a string for LLM context.
        Used in the IRAC generation prompt.
        """
        parts = [f"Act type: {self.act_type.value}"]
        if self.intent != IntentType.UNKNOWN:
            parts.append(f"Intent: {self.intent.value}")
        if self.victim_type != "unknown":
            parts.append(f"Victim: {self.victim_type}")
        if self.weapon_used:
            parts.append(f"Weapon: {self.weapon_description or 'yes'}")
        if self.victim_is_minor:
            parts.append("Victim is a minor")
        if self.public_servant_involved:
            parts.append("Public servant involved")
        if self.section_refs:
            parts.append(f"Explicit sections: {', '.join(self.section_refs)}")
        return " | ".join(parts)


# ── Rule patterns ─────────────────────────────────────────────────────────────

# Physical harm indicators
PHYSICAL_HARM_PATTERNS = [
    r'\b(beat|hit|punch|kick|stab|shoot|attack|injure|wound|hurt|assault|kill|murder|rape|kidnap)\b',
    r'\b(grievous hurt|bodily harm|physical assault|violent|weapon|rod|knife|gun|blade)\b',
]

# Financial crime indicators
FINANCIAL_PATTERNS = [
    r'\b(cheat|fraud|scam|steal|theft|rob|extort|blackmail|bribe|corrupt|forge|embezzle)\b',
    r'\b(money|property|payment|loan|investment|account|transaction|deceive|dishonest)\b',
]

# Cyber crime indicators
CYBER_PATTERNS = [
    r'\b(hack|cyber|online|internet|computer|email|phishing|malware|data|password)\b',
    r'\b(social media|whatsapp|digital|electronic|website|account|identity theft)\b',
]

# Property crime indicators
PROPERTY_PATTERNS = [
    r'\b(trespass|damage|vandal|arson|fire|break.in|burglary|property)\b',
]

# Against state indicators
STATE_PATTERNS = [
    r'\b(sedition|treason|terror|riot|unlawful assembly|public order|government|police)\b',
]

# Sexual offence indicators
SEXUAL_PATTERNS = [
    r'\b(rape|sexual assault|molestation|harassment|stalking|voyeur|obscene|indecent)\b',
]

# Intent indicators
VOLUNTARY_PATTERNS = [r'\b(deliberately|intentionally|on purpose|planned|premeditated|voluntary)\b']
ACCIDENTAL_PATTERNS = [r'\b(accident|accidentally|by mistake|unintentionally|did not mean)\b']
NEGLIGENT_PATTERNS = [r'\b(negligent|careless|reckless|rashly|without care|drunk driving)\b']
FRAUDULENT_PATTERNS = [r'\b(dishonestly|fraudulently|deceived|misrepresent|false|forged)\b']

# Weapon indicators
WEAPON_PATTERNS = [
    r'\b(rod|knife|gun|pistol|sword|blade|acid|fire|weapon|iron|stick|lathi|axe|bat)\b',
]

# Minor victim indicators
MINOR_PATTERNS = [
    r'\b(child|minor|kid|boy|girl|student|underage|juvenile|infant|baby)\b',
]

# Public servant indicators
PUBLIC_SERVANT_PATTERNS = [
    r'\b(police|officer|government|official|constable|inspector|judge|magistrate)\b',
]

# Query intent patterns
PUNISHMENT_QUERY_PATTERNS = [
    r'\b(punishment|penalty|sentence|jail|prison|fine|years|imprisonment)\b',
    r'\b(what will happen|what is the punishment|how many years)\b',
]
DEFINITION_QUERY_PATTERNS = [
    r'\b(what is|what does|define|meaning of|definition)\b',
    r'\b(what is meant by|explain|describe)\b',
]
PROCEDURE_QUERY_PATTERNS = [
    r'\b(how to|how do I|file|fir|complaint|report|arrest|bail|process|procedure)\b',
]
RIGHTS_QUERY_PATTERNS = [
    r'\b(my rights|right to|entitled|can I|am I allowed|legal right)\b',
]
SECTION_LOOKUP_PATTERNS = [
    r'\b(section|sec\.?|s\.)\s*\d+',
    r'\bwhat does section\b',
]


# ── Rule-based extractor ──────────────────────────────────────────────────────

def _match_any(text: str, patterns: list[str]) -> bool:
    """Returns True if any pattern matches the text."""
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def _find_weapon(text: str) -> tuple[bool, str]:
    """Finds weapon description if present."""
    for pattern in WEAPON_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return True, match.group(0).lower()
    return False, ""


def extract_facts_rule_based(query: str) -> FactPattern:
    """
    Fast rule-based fact extraction using regex patterns.
    Returns a FactPattern with a confidence score.

    Confidence scoring:
    - Each matched category adds to confidence
    - Multiple matches = higher confidence
    """
    fp = FactPattern()
    q = query.lower()
    confidence_points = 0

    # ── Act type detection ────────────────────────────────────────────────
    act_scores = {
        ActType.PHYSICAL_HARM:  sum(_match_any(q, [p]) for p in PHYSICAL_HARM_PATTERNS),
        ActType.FINANCIAL:      sum(_match_any(q, [p]) for p in FINANCIAL_PATTERNS),
        ActType.CYBER:          sum(_match_any(q, [p]) for p in CYBER_PATTERNS),
        ActType.PROPERTY:       sum(_match_any(q, [p]) for p in PROPERTY_PATTERNS),
        ActType.AGAINST_STATE:  sum(_match_any(q, [p]) for p in STATE_PATTERNS),
        ActType.SEXUAL:         sum(_match_any(q, [p]) for p in SEXUAL_PATTERNS),
    }

    best_act = max(act_scores, key=act_scores.get)
    if act_scores[best_act] > 0:
        fp.act_type = best_act
        confidence_points += act_scores[best_act]

    # ── Intent detection ──────────────────────────────────────────────────
    if _match_any(q, VOLUNTARY_PATTERNS):
        fp.intent = IntentType.VOLUNTARY
        confidence_points += 1
    elif _match_any(q, FRAUDULENT_PATTERNS):
        fp.intent = IntentType.FRAUDULENT
        confidence_points += 1
    elif _match_any(q, NEGLIGENT_PATTERNS):
        fp.intent = IntentType.NEGLIGENT
        confidence_points += 1
    elif _match_any(q, ACCIDENTAL_PATTERNS):
        fp.intent = IntentType.ACCIDENTAL
        confidence_points += 1

    # ── Aggravating factors ───────────────────────────────────────────────
    weapon_found, weapon_desc = _find_weapon(q)
    if weapon_found:
        fp.weapon_used = True
        fp.weapon_description = weapon_desc
        confidence_points += 1

    if _match_any(q, MINOR_PATTERNS):
        fp.victim_is_minor = True
        fp.victim_type = "child"
        confidence_points += 1

    if _match_any(q, PUBLIC_SERVANT_PATTERNS):
        fp.public_servant_involved = True
        confidence_points += 1

    # ── Query intent ──────────────────────────────────────────────────────
    if _match_any(q, SECTION_LOOKUP_PATTERNS):
        fp.query_intent = QueryIntent.SECTION_LOOKUP
        # Extract section numbers
        fp.section_refs = re.findall(
            r'(?:section|sec\.?|s\.)\s*(\d+[A-Za-z]?)',
            query, re.IGNORECASE
        )
        confidence_points += 2
    elif _match_any(q, PUNISHMENT_QUERY_PATTERNS):
        fp.query_intent = QueryIntent.PUNISHMENT_QUERY
        confidence_points += 1
    elif _match_any(q, DEFINITION_QUERY_PATTERNS):
        fp.query_intent = QueryIntent.DEFINITION_QUERY
        confidence_points += 1
    elif _match_any(q, PROCEDURE_QUERY_PATTERNS):
        fp.query_intent = QueryIntent.PROCEDURE_QUERY
        confidence_points += 1
    elif _match_any(q, RIGHTS_QUERY_PATTERNS):
        fp.query_intent = QueryIntent.RIGHTS_QUERY
        confidence_points += 1
    else:
        fp.query_intent = QueryIntent.OFFENCE_QUERY

    # ── Normalise confidence ──────────────────────────────────────────────
    # Max realistic points ~ 7, normalise to 0-1
    fp.confidence = min(1.0, confidence_points / 5.0)
    fp.method = "rule_based"

    logger.debug(
        f"Fact extraction (rule-based): act={fp.act_type.value}, "
        f"intent={fp.intent.value}, confidence={fp.confidence:.2f}"
    )
    return fp


def extract_facts(query: str) -> FactPattern:
    """
    Main entry point for fact extraction.
    Uses rule-based extraction (LLM-based added in Sprint 5+).

    Args:
        query: Plain language user query

    Returns:
        FactPattern with structured legal facts
    """
    return extract_facts_rule_based(query)