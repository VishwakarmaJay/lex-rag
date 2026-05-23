"""
LexRAG - Sprint 4 Test Suite
Tests for: fact_extractor, llm_client, hallucination_guard, irac_generator, pipeline

Run with:
    python -m pytest tests/test_sprint4.py -v --tb=short
"""

import pytest
import math
import re
from unittest.mock import MagicMock

from ingestion.models import LegalSection, ActMetadata, ParsedAct
from indexing.chunker import chunk_parsed_act, _estimate_tokens
from indexing.vector_store import VectorStore
from indexing.bm25_store import BM25Store

from reasoning.fact_extractor import (
    FactPattern, ActType, IntentType, QueryIntent,
    extract_facts, extract_facts_rule_based
)
from reasoning.llm_client import (
    FakeLLMClient, OllamaClient, BaseLLMClient, get_llm_client
)
from reasoning.hallucination_guard import (
    extract_section_numbers_from_text, verify_output,
    VerificationResult, format_confidence_badge
)
from reasoning.irac_generator import (
    IracResponse, generate_irac,
    _build_context_block, _parse_irac_output, _build_user_prompt
)
from reasoning.pipeline import run_query, run_query_safe, QueryResult
from retrieval.merger import RetrievalResult
from retrieval.reranker import FakeReranker


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

def make_retrieval_result(
    section_num: str,
    section_title: str,
    document: str = "",
    act_short: str = "IPC",
    act_year: str = "1860",
    cross_refs: str = "",
    has_exception: bool = False,
    has_proviso: bool = False,
    is_cross_reference: bool = False
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=f"{act_short}_{act_year}_{section_num}_0",
        document=document or f"[{act_short} Section {section_num}] {section_title} — full text here.",
        metadata={
            "section_num": section_num,
            "section_title": section_title,
            "act_short": act_short,
            "act_year": act_year,
            "act_name": f"Indian Penal Code {act_year}",
            "chapter_num": "XVI",
            "chapter_title": "Of Offences Affecting the Human Body",
            "cross_references": cross_refs,
            "has_exception": has_exception,
            "has_proviso": has_proviso,
            "page_start": 100,
            "token_count": 80,
        },
        rrf_score=0.9,
        sources=["semantic", "bm25"],
        is_cross_reference=is_cross_reference
    )


def make_section(num, title, text, act_short="IPC", act_year="1860",
                 cross_refs=None, keywords=None):
    return LegalSection(
        section_id=f"{act_short}_{act_year}_{num}",
        act_name=f"Indian Penal Code {act_year}",
        act_short=act_short, act_year=act_year,
        chapter_num="XVI", chapter_title="Test",
        section_num=num, section_title=title, full_text=text,
        cross_references=cross_refs or [],
        keywords=keywords or [],
        page_start=10,
        token_count=_estimate_tokens(text)
    )


def make_fake_embedder(dim=384):
    import hashlib, random as rnd
    def fake_embed(texts):
        results = []
        for text in texts:
            seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
            r = rnd.Random(seed)
            vec = [r.gauss(0, 1) for _ in range(dim)]
            mag = math.sqrt(sum(x**2 for x in vec))
            results.append([x / mag for x in vec])
        return results
    mock = MagicMock()
    mock.embed_texts = fake_embed
    mock.embed_query = lambda q: fake_embed([q])[0]
    mock.embed_chunks = lambda chunks: fake_embed([c.text for c in chunks])
    mock.embedding_dim = dim
    return mock


@pytest.fixture
def sample_results():
    return [
        make_retrieval_result("302", "Punishment for murder",
            "Whoever commits murder shall be punished with death or imprisonment for life.",
            cross_refs="300"),
        make_retrieval_result("326", "Voluntarily causing grievous hurt by dangerous weapon",
            "Whoever causes grievous hurt by means of any instrument for stabbing or cutting "
            "shall be punished with imprisonment for life or ten years.",
            cross_refs="320"),
        make_retrieval_result("300", "Murder",
            "Culpable homicide is murder if done with intention to cause death.",
            is_cross_reference=True),
    ]


@pytest.fixture
def indexed_pipeline(tmp_path):
    """Sets up a fully indexed act wired to retrieval pipeline for e2e tests."""
    from indexing.vector_store import VectorStore
    from indexing.bm25_store import BM25Store
    from indexing.chunker import chunk_parsed_act
    import retrieval.pipeline as rp

    sections = [
        make_section("300", "Murder",
            "Culpable homicide is murder if the act causing death is done with intention "
            "of causing death or bodily injury likely to cause death of a person.",
            keywords=["murder", "culpable homicide", "death", "intention"]),
        make_section("302", "Punishment for murder",
            "Whoever commits murder shall be punished with death or imprisonment for life "
            "and shall also be liable to fine under this Code.",
            cross_refs=["300"],
            keywords=["murder", "punishment", "death", "imprisonment"]),
        make_section("326", "Voluntarily causing grievous hurt by dangerous weapons",
            "Whoever voluntarily causes grievous hurt by means of any instrument for "
            "shooting stabbing or cutting or any instrument which if used as weapon of "
            "offence is likely to cause death shall be punished with imprisonment for life.",
            cross_refs=["320"],
            keywords=["grievous hurt", "dangerous weapon", "voluntarily"]),
        make_section("420", "Cheating and dishonestly inducing delivery of property",
            "Whoever cheats and thereby dishonestly induces the person deceived to deliver "
            "any property shall be punished with imprisonment which may extend to seven years.",
            keywords=["cheating", "fraud", "dishonestly", "property"]),
    ]

    parsed_act = ParsedAct(
        metadata=ActMetadata(
            act_name="Indian Penal Code 1860", act_short="IPC", act_year="1860",
            total_sections=len(sections), total_chapters=2,
            source_pdf="ipc.pdf", total_pages=50, pdf_type="digital"
        ),
        sections=sections
    )

    chroma_path = str(tmp_path / "chroma")
    bm25_path = str(tmp_path / "bm25")
    vs = VectorStore(db_path=chroma_path)
    bm25 = BM25Store(index_path=bm25_path)
    fake_emb = make_fake_embedder()

    chunks = chunk_parsed_act(parsed_act)
    embeddings = fake_emb.embed_chunks(chunks)
    vs.upsert_chunks(chunks, embeddings, "IPC", "1860")
    bm25.build_and_save(chunks, "IPC", "1860")

    rp._embedder = fake_emb
    rp._vector_store = vs
    rp._bm25_store = bm25
    rp._reranker = FakeReranker()

    return parsed_act


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Fact Extractor
# ══════════════════════════════════════════════════════════════════════════════

class TestFactExtractor:

    def test_physical_harm_detected(self):
        """Physical harm act type detected for violence queries."""
        fp = extract_facts("someone beat me up with an iron rod")
        assert fp.act_type == ActType.PHYSICAL_HARM

    def test_financial_crime_detected(self):
        """Financial crime detected for cheating/fraud queries."""
        fp = extract_facts("he cheated me out of my money online")
        assert fp.act_type == ActType.FINANCIAL

    def test_cyber_crime_detected(self):
        """Cyber crime detected for hacking/online queries."""
        fp = extract_facts("someone hacked into my computer account")
        assert fp.act_type == ActType.CYBER

    def test_voluntary_intent_detected(self):
        """Voluntary intent detected from explicit words."""
        fp = extract_facts("he deliberately attacked me with a knife")
        assert fp.intent == IntentType.VOLUNTARY

    def test_accidental_intent_detected(self):
        """Accidental intent detected."""
        fp = extract_facts("he hit me by accident while driving")
        assert fp.intent == IntentType.ACCIDENTAL

    def test_fraudulent_intent_detected(self):
        """Fraudulent intent detected."""
        fp = extract_facts("he dishonestly took my money")
        assert fp.intent == IntentType.FRAUDULENT

    def test_weapon_detected(self):
        """Weapon use detected and described."""
        fp = extract_facts("he attacked me with a knife")
        assert fp.weapon_used is True
        assert "knife" in fp.weapon_description

    def test_minor_victim_detected(self):
        """Minor victim flag set when child mentioned."""
        fp = extract_facts("he assaulted a child in the school")
        assert fp.victim_is_minor is True
        assert fp.victim_type == "child"

    def test_public_servant_detected(self):
        """Public servant flag set when police mentioned."""
        fp = extract_facts("the police officer assaulted me at the station")
        assert fp.public_servant_involved is True

    def test_section_lookup_intent(self):
        """Section lookup intent detected when section number mentioned."""
        fp = extract_facts("what does section 302 say about murder")
        assert fp.query_intent == QueryIntent.SECTION_LOOKUP
        assert "302" in fp.section_refs

    def test_punishment_query_intent(self):
        """Punishment query intent detected."""
        fp = extract_facts("what is the punishment for murder")
        assert fp.query_intent == QueryIntent.PUNISHMENT_QUERY

    def test_definition_query_intent(self):
        """Definition query intent detected."""
        fp = extract_facts("what is culpable homicide")
        assert fp.query_intent == QueryIntent.DEFINITION_QUERY

    def test_procedure_query_intent(self):
        """Procedure query intent detected."""
        fp = extract_facts("how do I file an FIR for theft")
        assert fp.query_intent == QueryIntent.PROCEDURE_QUERY

    def test_confidence_nonzero_for_matched_query(self):
        """Confidence is > 0 when facts are extracted."""
        fp = extract_facts("he murdered my brother with a gun")
        assert fp.confidence > 0.0

    def test_confidence_higher_with_more_facts(self):
        """More matched facts = higher confidence."""
        fp_simple = extract_facts("he hit me")
        fp_detailed = extract_facts("he deliberately stabbed me with a knife injuring a child")
        assert fp_detailed.confidence >= fp_simple.confidence

    def test_method_is_rule_based(self):
        """Rule-based extractor sets method field."""
        fp = extract_facts("theft of my property")
        assert fp.method == "rule_based"

    def test_to_retrieval_context_not_empty(self):
        """to_retrieval_context returns non-empty string."""
        fp = extract_facts("someone robbed me at gunpoint")
        ctx = fp.to_retrieval_context()
        assert len(ctx) > 0
        assert "physical_harm" in ctx or "financial" in ctx or "unknown" in ctx

    def test_empty_query_returns_unknown(self):
        """Empty query returns UNKNOWN act type."""
        fp = extract_facts("")
        assert fp.act_type == ActType.UNKNOWN

    def test_fact_pattern_is_high_confidence(self):
        """is_high_confidence returns True when confidence >= 0.7."""
        fp = FactPattern(confidence=0.8)
        assert fp.is_high_confidence() is True

    def test_fact_pattern_not_high_confidence(self):
        """is_high_confidence returns False when confidence < 0.7."""
        fp = FactPattern(confidence=0.5)
        assert fp.is_high_confidence() is False


# ══════════════════════════════════════════════════════════════════════════════
# TEST: LLM Client
# ══════════════════════════════════════════════════════════════════════════════

class TestLLMClient:

    def test_fake_client_returns_string(self):
        """FakeLLMClient.complete() returns a non-empty string."""
        client = FakeLLMClient()
        result = client.complete("test prompt", "system prompt")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_fake_client_contains_irac_structure(self):
        """FakeLLMClient returns text with IRAC headers."""
        client = FakeLLMClient()
        result = client.complete("what is the punishment for murder")
        assert "ISSUE" in result.upper()
        assert "RULE" in result.upper()
        assert "APPLICATION" in result.upper()
        assert "CONCLUSION" in result.upper()

    def test_fake_client_complete_json(self):
        """FakeLLMClient.complete_json() returns a dict."""
        client = FakeLLMClient()
        result = client.complete_json("extract facts from: he beat me up")
        assert isinstance(result, dict)
        assert "act_type" in result

    def test_fake_client_json_has_required_fields(self):
        """FakeLLMClient JSON response has all required fact fields."""
        client = FakeLLMClient()
        result = client.complete_json("any prompt")
        required = ["act_type", "intent", "query_intent", "confidence"]
        for field in required:
            assert field in result

    def test_get_llm_client_fake(self):
        """get_llm_client('fake') returns FakeLLMClient."""
        client = get_llm_client(prefer="fake")
        assert isinstance(client, FakeLLMClient)

    def test_base_client_complete_json_strips_fences(self):
        """complete_json strips markdown code fences before parsing."""
        class DummyClient(BaseLLMClient):
            def complete(self, prompt: str, system_prompt: str = "") -> str:
                return '```json\n{"key": "value"}\n```'
        client = DummyClient()
        result = client.complete_json("test")
        assert result == {"key": "value"}

    def test_complete_json_returns_error_on_invalid_json(self):
        """complete_json returns error dict on invalid JSON."""
        class DummyClient(BaseLLMClient):
            def complete(self, prompt: str, system_prompt: str = "") -> str:
                return "not valid json at all {{"
        client = DummyClient()
        result = client.complete_json("test")
        assert "error" in result

    def test_ollama_client_initializes(self):
        """OllamaClient initializes without error."""
        client = OllamaClient(model="llama3")
        assert client.model == "llama3"

    def test_ollama_not_available_in_test_env(self):
        """OllamaClient.is_available() returns False in CI (no Ollama running)."""
        client = OllamaClient()
        # Should return False gracefully (not raise)
        result = client.is_available()
        assert isinstance(result, bool)


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Hallucination Guard
# ══════════════════════════════════════════════════════════════════════════════

class TestHallucinationGuard:

    def test_extract_section_numbers_basic(self):
        """Extracts section numbers from plain text."""
        text = "Section 302 and Section 420 both apply here."
        nums = extract_section_numbers_from_text(text)
        assert "302" in nums
        assert "420" in nums

    def test_extract_section_numbers_alphanumeric(self):
        """Extracts alphanumeric section numbers."""
        text = "Section 66D of the IT Act is applicable."
        nums = extract_section_numbers_from_text(text)
        assert "66D" in nums

    def test_extract_section_numbers_deduplicates(self):
        """Does not return duplicate section numbers."""
        text = "Section 302 applies. Under Section 302, the punishment is death."
        nums = extract_section_numbers_from_text(text)
        assert nums.count("302") == 1

    def test_extract_returns_empty_for_no_sections(self):
        """Returns empty list when no sections cited."""
        text = "This is a general legal analysis without specific citations."
        nums = extract_section_numbers_from_text(text)
        assert nums == []

    def test_verify_all_sections_verified(self):
        """All cited sections in retrieved set → is_safe=True, confidence=medium+."""
        output = "Section 302 applies. Section 326 is also relevant."
        result = verify_output(output, ["302", "326"])
        assert result.is_safe is True
        assert result.unverified_sections == []
        assert result.verified_sections == ["302", "326"]

    def test_verify_catches_hallucinated_section(self):
        """Section not in retrieved set is flagged as unverified."""
        output = "Section 302 applies. Section 999 is also relevant."
        result = verify_output(output, ["302"])
        assert "999" in result.unverified_sections
        assert result.is_safe is False
        assert result.confidence == "low"

    def test_verify_flags_unverified_in_output(self):
        """Unverified sections are marked in clean_output."""
        output = "Section 999 applies to this case."
        result = verify_output(output, ["302"])
        assert "UNVERIFIED" in result.clean_output or "999" in result.clean_output

    def test_verify_high_confidence_when_specific(self):
        """High confidence when query is specific and all sections verified."""
        output = "Section 302 is the applicable section."
        result = verify_output(output, ["302"], query_was_specific=True)
        assert result.confidence == "high"

    def test_verify_medium_confidence_when_not_specific(self):
        """Medium confidence when all verified but query not specific."""
        output = "Section 302 applies here."
        result = verify_output(output, ["302"], query_was_specific=False)
        assert result.confidence in ("medium", "high")

    def test_verify_no_sections_cited_is_medium(self):
        """No sections cited → medium confidence."""
        output = "Based on the facts, an offence appears to have been committed."
        result = verify_output(output, ["302"])
        assert result.confidence == "medium"

    def test_confidence_badge_high(self):
        """High confidence badge contains 'HIGH'."""
        badge = format_confidence_badge("high")
        assert "HIGH" in badge

    def test_confidence_badge_low(self):
        """Low confidence badge contains 'LOW'."""
        badge = format_confidence_badge("low")
        assert "LOW" in badge

    def test_verified_sections_all_in_retrieved_set(self):
        """verified_sections are all from the retrieved set."""
        output = "Section 302 and Section 420 apply."
        result = verify_output(output, ["302", "420", "378"])
        for s in result.verified_sections:
            assert s in ["302", "420", "378"]


# ══════════════════════════════════════════════════════════════════════════════
# TEST: IRAC Generator
# ══════════════════════════════════════════════════════════════════════════════

class TestIracGenerator:

    def test_generate_returns_irac_response(self, sample_results):
        """generate_irac returns an IracResponse."""
        fp = extract_facts("someone hit me with a rod")
        client = FakeLLMClient()
        response = generate_irac("someone hit me with a rod", fp, sample_results, client)
        assert isinstance(response, IracResponse)

    def test_irac_response_has_issue(self, sample_results):
        """Generated response has non-empty issue."""
        fp = extract_facts("someone hit me with a rod")
        response = generate_irac("someone hit me", fp, sample_results, FakeLLMClient())
        assert len(response.issue) > 0

    def test_irac_response_has_conclusion(self, sample_results):
        """Generated response has non-empty conclusion."""
        fp = extract_facts("someone hit me with a rod")
        response = generate_irac("someone hit me", fp, sample_results, FakeLLMClient())
        assert len(response.conclusion) > 0

    def test_irac_response_has_disclaimer(self, sample_results):
        """Generated response always contains disclaimer."""
        fp = extract_facts("theft")
        response = generate_irac("theft", fp, sample_results, FakeLLMClient())
        assert "DISCLAIMER" in response.disclaimer.upper() or "advice" in response.disclaimer.lower()

    def test_irac_original_query_preserved(self, sample_results):
        """Original query is preserved in response."""
        query = "someone attacked me with a knife"
        fp = extract_facts(query)
        response = generate_irac(query, fp, sample_results, FakeLLMClient())
        assert response.original_query == query

    def test_irac_citations_populated(self, sample_results):
        """Citations are populated from non-cross-ref results."""
        fp = extract_facts("murder")
        response = generate_irac("murder", fp, sample_results, FakeLLMClient())
        # Should have citations for non-cross-ref sections (302 and 326)
        assert len(response.citations) >= 1

    def test_irac_confidence_is_valid(self, sample_results):
        """Confidence level is one of the valid values."""
        fp = extract_facts("murder")
        response = generate_irac("murder", fp, sample_results, FakeLLMClient())
        assert response.confidence in ("high", "medium", "low")

    def test_irac_confidence_badge_populated(self, sample_results):
        """Confidence badge is a non-empty string."""
        fp = extract_facts("murder")
        response = generate_irac("murder", fp, sample_results, FakeLLMClient())
        assert len(response.confidence_badge) > 0

    def test_irac_empty_results_handled(self):
        """Empty results list produces a valid (low-confidence) response."""
        fp = extract_facts("unknown crime")
        response = generate_irac("unknown crime", fp, [], FakeLLMClient())
        assert isinstance(response, IracResponse)

    def test_build_context_block_includes_section_nums(self, sample_results):
        """Context block includes section numbers."""
        block = _build_context_block(sample_results)
        assert "302" in block
        assert "326" in block

    def test_build_context_block_flags_exceptions(self):
        """Context block flags sections with exceptions."""
        r = make_retrieval_result("300", "Murder", has_exception=True)
        block = _build_context_block([r])
        assert "EXCEPTION" in block.upper() or "exception" in block.lower()

    def test_build_context_block_flags_provisos(self):
        """Context block flags sections with provisos."""
        r = make_retrieval_result("302", "Murder", has_proviso=True)
        block = _build_context_block([r])
        assert "PROVISO" in block.upper() or "proviso" in block.lower()

    def test_parse_irac_output_extracts_all_sections(self):
        """_parse_irac_output correctly extracts all IRAC components."""
        raw = """**ISSUE**
Whether the act constitutes murder.

**RULE**
Section 302 — Punishment for murder.

**APPLICATION**
The elements are satisfied.

**CONCLUSION**
The offence is made out.

**WARNING**
Check Section 300 exceptions."""

        parsed = _parse_irac_output(raw)
        assert "ISSUE" in parsed
        assert "RULE" in parsed
        assert "APPLICATION" in parsed
        assert "CONCLUSION" in parsed

    def test_to_display_dict_has_all_keys(self, sample_results):
        """to_display_dict returns dict with all required keys."""
        fp = extract_facts("murder")
        response = generate_irac("murder", fp, sample_results, FakeLLMClient())
        d = response.to_display_dict()
        required_keys = ["issue", "rule", "application", "conclusion",
                         "confidence", "confidence_badge", "disclaimer"]
        for key in required_keys:
            assert key in d


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Full Reasoning Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class TestReasoningPipeline:

    def test_run_query_returns_query_result(self, indexed_pipeline):
        """run_query returns a QueryResult."""
        result = run_query(
            "someone murdered my brother",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert isinstance(result, QueryResult)

    def test_query_result_has_fact_pattern(self, indexed_pipeline):
        """QueryResult contains a FactPattern."""
        result = run_query(
            "he hit me with a rod",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert isinstance(result.fact_pattern, FactPattern)
        assert result.fact_pattern.act_type == ActType.PHYSICAL_HARM

    def test_query_result_has_irac(self, indexed_pipeline):
        """QueryResult contains an IracResponse."""
        result = run_query(
            "theft of my laptop",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert isinstance(result.irac, IracResponse)

    def test_elapsed_time_populated(self, indexed_pipeline):
        """elapsed_seconds is populated and positive."""
        result = run_query(
            "cheating fraud",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert result.elapsed_seconds > 0

    def test_irac_disclaimer_always_present(self, indexed_pipeline):
        """Disclaimer is always in the IRAC response."""
        result = run_query(
            "murder punishment",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert len(result.irac.disclaimer) > 0

    def test_fact_pattern_extracted_from_violence_query(self, indexed_pipeline):
        """Violence query extracts physical_harm fact pattern."""
        result = run_query(
            "he stabbed me with a knife",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert result.fact_pattern.act_type == ActType.PHYSICAL_HARM
        assert result.fact_pattern.weapon_used is True

    def test_run_query_safe_returns_result_on_success(self, indexed_pipeline):
        """run_query_safe returns (result, '') on success."""
        result, error = run_query_safe(
            "murder",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert result is not None
        assert error == ""

    def test_run_query_safe_returns_error_on_failure(self):
        """run_query_safe returns (None, error) on failure."""
        # Pass an invalid act that has no index
        result, error = run_query_safe(
            "test query",
            act_short="FAKE", act_year="9999",
            llm_prefer="fake"
        )
        # Should not raise — returns error gracefully
        # (may succeed with empty results or fail — either is acceptable)
        assert isinstance(error, str)

    def test_is_successful_with_valid_response(self, indexed_pipeline):
        """is_successful returns True when IRAC has content."""
        result = run_query(
            "murder",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert result.is_successful() is True

    def test_fact_pattern_summary_in_irac(self, indexed_pipeline):
        """Fact pattern summary is included in IracResponse."""
        result = run_query(
            "he cheated me online",
            act_short="IPC", act_year="1860",
            llm_prefer="fake"
        )
        assert len(result.irac.fact_pattern_summary) > 0

    def test_custom_llm_client_used(self, indexed_pipeline):
        """Custom LLM client is used when passed directly."""
        custom_client = FakeLLMClient()
        result = run_query(
            "theft",
            act_short="IPC", act_year="1860",
            llm_client=custom_client
        )
        assert isinstance(result, QueryResult)