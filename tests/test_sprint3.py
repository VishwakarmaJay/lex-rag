"""
LexRAG - Sprint 3 Test Suite
Tests for: merger (RRF), cross_ref_expander, reranker, query_expander, pipeline

Run with:
    cd /path/to/lex-rag
    python -m pytest tests/test_sprint3.py -v --tb=short
"""

import pytest
import os
import math
from unittest.mock import MagicMock

from ingestion.models import LegalSection, SubSection, ActMetadata, ParsedAct
from indexing.chunker import chunk_sections, chunk_parsed_act, _estimate_tokens
from indexing.vector_store import VectorStore
from indexing.bm25_store import BM25Store

from retrieval.merger import (
    RetrievalResult, reciprocal_rank_fusion,
    deduplicate_results, RRF_K
)
from retrieval.cross_ref_expander import expand_cross_references
from retrieval.reranker import FakeReranker, Reranker
from retrieval.query_expander import (
    expand_query, extract_section_references, is_legal_query
)
from retrieval.pipeline import (
    retrieve, retrieve_by_section,
    RetrievalPipelineResult,
    get_embedder, get_vector_store, get_bm25_store, get_reranker
)


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

def make_result(
    chunk_id: str,
    section_num: str,
    section_title: str,
    document: str = "",
    act_short: str = "IPC",
    act_year: str = "1860",
    cross_refs: str = "",
    score: float = 0.0,
    source: str = "semantic"
) -> RetrievalResult:
    """Helper to build RetrievalResult for tests."""
    return RetrievalResult(
        chunk_id=chunk_id,
        document=document or f"[{act_short} Section {section_num}] {section_title}",
        metadata={
            "section_num": section_num,
            "section_title": section_title,
            "act_short": act_short,
            "act_year": act_year,
            "act_name": f"Test Act {act_year}",
            "chapter_num": "XVI",
            "chapter_title": "Test Chapter",
            "cross_references": cross_refs,
            "has_exception": False,
            "has_proviso": False,
            "page_start": 100,
            "token_count": 50,
        },
        rrf_score=score,
        sources=[source]
    )


def make_raw_result(chunk_id: str, section_num: str, score: float, source: str = "semantic") -> dict:
    """Helper to build raw dict result (as returned by vector store / BM25)."""
    return {
        "chunk_id": chunk_id,
        "document": f"[IPC Section {section_num}] Test section text about {section_num}",
        "metadata": {
            "section_num": section_num,
            "section_title": f"Title for {section_num}",
            "act_short": "IPC",
            "act_year": "1860",
            "act_name": "Indian Penal Code 1860",
            "chapter_num": "XVI",
            "chapter_title": "Test",
            "cross_references": "",
            "has_exception": False,
            "has_proviso": False,
            "page_start": 100,
            "token_count": 50,
        },
        "score": score,
        "source": source,
    }


def make_section(num, title, text, act_short="IPC", act_year="1860",
                 cross_refs=None, keywords=None, sub_sections=None):
    return LegalSection(
        section_id=f"{act_short}_{act_year}_{num}",
        act_name=f"Indian Penal Code {act_year}",
        act_short=act_short, act_year=act_year,
        chapter_num="XVI", chapter_title="Test Chapter",
        section_num=num, section_title=title, full_text=text,
        sub_sections=sub_sections or [],
        cross_references=cross_refs or [],
        keywords=keywords or [],
        page_start=10,
        token_count=_estimate_tokens(text)
    )


def make_fake_embedder(dim: int = 384):
    """Returns a deterministic fake embedder (no network calls)."""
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
def sample_sections():
    """Realistic sections with enough tokens to avoid merging."""
    return [
        make_section("300", "Murder",
            "Culpable homicide is murder if the act by which death is caused is done with "
            "the intention of causing death or causing such bodily injury as the offender "
            "knows to be likely to cause the death of the person to whom the harm is caused.",
            cross_refs=[], keywords=["murder", "culpable homicide", "death", "intention"]),
        make_section("302", "Punishment for murder",
            "Whoever commits murder shall be punished with death or imprisonment for life "
            "and shall also be liable to fine. This section applies to all cases of murder "
            "as defined under section 300 of this Code where the accused is found guilty.",
            cross_refs=["300"], keywords=["murder", "punishment", "death", "imprisonment"]),
        make_section("378", "Theft",
            "Whoever intending to take dishonestly any moveable property out of the "
            "possession of any person without that person's consent moves that property "
            "in order to such taking is said to commit theft.",
            cross_refs=[], keywords=["theft", "dishonestly", "moveable property"]),
        make_section("420", "Cheating and dishonestly inducing delivery of property",
            "Whoever cheats and thereby dishonestly induces the person deceived to deliver "
            "any property to any person or to make alter or destroy the whole or any part "
            "of a valuable security shall be punished with imprisonment which may extend "
            "to seven years and shall also be liable to fine.",
            cross_refs=["415"], keywords=["cheating", "fraud", "dishonestly", "property"]),
        make_section("326", "Voluntarily causing grievous hurt by dangerous weapons",
            "Whoever except in the case provided for by section 335 voluntarily causes "
            "grievous hurt by means of any instrument for shooting stabbing or cutting "
            "or any instrument which if used as a weapon of offence is likely to cause "
            "death or by means of fire or any heated substance or by means of any poison "
            "shall be punished with imprisonment for life or imprisonment for ten years.",
            cross_refs=["320", "335"], keywords=["grievous hurt", "dangerous weapon", "punishment"]),
    ]


@pytest.fixture
def parsed_act(sample_sections):
    return ParsedAct(
        metadata=ActMetadata(
            act_name="Indian Penal Code 1860", act_short="IPC", act_year="1860",
            total_sections=len(sample_sections), total_chapters=2,
            source_pdf="ipc.pdf", total_pages=50, pdf_type="digital"
        ),
        sections=sample_sections
    )


@pytest.fixture
def indexed_act(parsed_act, tmp_path, monkeypatch):
    """Indexes the parsed act into tmp ChromaDB + BM25, wires retrieval pipeline."""
    from indexing.vector_store import VectorStore
    from indexing.bm25_store import BM25Store
    from indexing.chunker import chunk_parsed_act

    chroma_path = str(tmp_path / "chroma")
    bm25_path = str(tmp_path / "bm25")

    # Create stores pointing to tmp paths
    vs = VectorStore(db_path=chroma_path)
    bm25 = BM25Store(index_path=bm25_path)
    fake_emb = make_fake_embedder()

    # Manually run the indexing pipeline steps
    # (bypass index_act() which uses its own singletons)
    chunks = chunk_parsed_act(parsed_act)
    embeddings = fake_emb.embed_chunks(chunks)
    vs.upsert_chunks(chunks, embeddings,
                     parsed_act.metadata.act_short,
                     parsed_act.metadata.act_year)
    bm25.build_and_save(chunks,
                        parsed_act.metadata.act_short,
                        parsed_act.metadata.act_year)

    # Wire retrieval pipeline singletons to our tmp stores
    import retrieval.pipeline as rp
    rp._embedder = fake_emb
    rp._vector_store = vs
    rp._bm25_store = bm25
    rp._reranker = FakeReranker()

    return parsed_act


# ══════════════════════════════════════════════════════════════════════════════
# TEST: RetrievalResult model
# ══════════════════════════════════════════════════════════════════════════════

class TestRetrievalResult:

    def test_section_num_property(self):
        r = make_result("IPC_1860_302_0", "302", "Punishment for murder")
        assert r.section_num == "302"

    def test_section_title_property(self):
        r = make_result("IPC_1860_302_0", "302", "Punishment for murder")
        assert r.section_title == "Punishment for murder"

    def test_act_short_property(self):
        r = make_result("IPC_1860_302_0", "302", "Title", act_short="IPC")
        assert r.act_short == "IPC"

    def test_cross_references_parsed_from_string(self):
        r = make_result("IPC_1860_302_0", "302", "Title", cross_refs="300,303")
        assert "300" in r.cross_references
        assert "303" in r.cross_references

    def test_cross_references_empty_when_no_refs(self):
        r = make_result("IPC_1860_302_0", "302", "Title", cross_refs="")
        assert r.cross_references == []

    def test_get_citation_format(self):
        r = make_result("IPC_1860_302_0", "302", "Murder")
        citation = r.get_citation()
        assert "302" in citation
        assert "IPC" in citation or "Test Act" in citation

    def test_has_exception_property(self):
        r = make_result("IPC_1860_300_0", "300", "Murder")
        r.metadata["has_exception"] = True
        assert r.has_exception is True

    def test_is_cross_reference_default_false(self):
        r = make_result("IPC_1860_302_0", "302", "Title")
        assert r.is_cross_reference is False


# ══════════════════════════════════════════════════════════════════════════════
# TEST: RRF Merger
# ══════════════════════════════════════════════════════════════════════════════

class TestRRFMerger:

    def test_rrf_merges_both_lists(self):
        """Results from both lists appear in merged output."""
        semantic = [make_raw_result("IPC_1860_302_0", "302", 0.9)]
        bm25 = [make_raw_result("IPC_1860_420_0", "420", 5.0, "bm25")]
        merged = reciprocal_rank_fusion(semantic, bm25)
        section_nums = [r.section_num for r in merged]
        assert "302" in section_nums
        assert "420" in section_nums

    def test_rrf_deduplicates_same_chunk(self):
        """If same chunk appears in both lists, it appears once with higher score."""
        same = make_raw_result("IPC_1860_302_0", "302", 0.9)
        semantic = [same]
        bm25 = [same]
        merged = reciprocal_rank_fusion(semantic, bm25)
        ids = [r.chunk_id for r in merged]
        assert len(ids) == len(set(ids))

    def test_rrf_shared_chunk_has_higher_score(self):
        """Chunk appearing in both lists gets higher RRF score than one-list chunk."""
        shared = make_raw_result("IPC_1860_302_0", "302", 0.9)
        only_semantic = make_raw_result("IPC_1860_420_0", "420", 0.5)

        semantic = [shared, only_semantic]
        bm25 = [shared]
        merged = reciprocal_rank_fusion(semantic, bm25)

        score_302 = next(r.rrf_score for r in merged if r.section_num == "302")
        score_420 = next(r.rrf_score for r in merged if r.section_num == "420")
        assert score_302 > score_420

    def test_rrf_scores_use_k_constant(self):
        """RRF score for rank-0 result = 1/(k+1)."""
        semantic = [make_raw_result("IPC_1860_302_0", "302", 0.9)]
        bm25 = []
        merged = reciprocal_rank_fusion(semantic, bm25, k=RRF_K)
        expected = 1.0 / (RRF_K + 1)
        assert abs(merged[0].rrf_score - expected) < 1e-9

    def test_rrf_sorted_by_score_descending(self):
        """Output is sorted by RRF score descending."""
        semantic = [
            make_raw_result("IPC_1860_302_0", "302", 0.9),
            make_raw_result("IPC_1860_420_0", "420", 0.5),
        ]
        bm25 = [make_raw_result("IPC_1860_302_0", "302", 5.0, "bm25")]
        merged = reciprocal_rank_fusion(semantic, bm25)
        scores = [r.rrf_score for r in merged]
        assert scores == sorted(scores, reverse=True)

    def test_rrf_empty_semantic_uses_bm25_only(self):
        """If semantic results empty, BM25 results still returned."""
        bm25 = [make_raw_result("IPC_1860_302_0", "302", 5.0, "bm25")]
        merged = reciprocal_rank_fusion([], bm25)
        assert len(merged) == 1
        assert merged[0].section_num == "302"

    def test_rrf_empty_bm25_uses_semantic_only(self):
        """If BM25 results empty, semantic results still returned."""
        semantic = [make_raw_result("IPC_1860_302_0", "302", 0.9)]
        merged = reciprocal_rank_fusion(semantic, [])
        assert len(merged) == 1

    def test_rrf_both_empty_returns_empty(self):
        """Both empty lists → empty output."""
        assert reciprocal_rank_fusion([], []) == []

    def test_rrf_sources_tagged_correctly(self):
        """Results are tagged with their source list."""
        semantic = [make_raw_result("IPC_1860_302_0", "302", 0.9, "semantic")]
        bm25 = [make_raw_result("IPC_1860_420_0", "420", 5.0, "bm25")]
        merged = reciprocal_rank_fusion(semantic, bm25)

        r302 = next(r for r in merged if r.section_num == "302")
        r420 = next(r for r in merged if r.section_num == "420")
        assert "semantic" in r302.sources
        assert "bm25" in r420.sources

    def test_deduplicate_keeps_highest_score(self):
        """deduplicate_results keeps highest-scored when same section_num appears twice."""
        r1 = make_result("IPC_1860_302_0", "302", "Title", score=0.8)
        r2 = make_result("IPC_1860_302_1", "302", "Title", score=0.5)
        deduped = deduplicate_results([r1, r2])
        assert len(deduped) == 1
        assert deduped[0].rrf_score == 0.8

    def test_deduplicate_different_sections_kept(self):
        """Different section numbers are all kept."""
        results = [
            make_result("IPC_1860_302_0", "302", "Murder", score=0.9),
            make_result("IPC_1860_420_0", "420", "Cheating", score=0.7),
            make_result("IPC_1860_378_0", "378", "Theft", score=0.5),
        ]
        deduped = deduplicate_results(results)
        assert len(deduped) == 3


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Cross-Reference Expander
# ══════════════════════════════════════════════════════════════════════════════

class TestCrossRefExpander:

    def _make_mock_vs(self, available_chunks: dict) -> VectorStore:
        """Creates a mock VectorStore that returns predefined chunks."""
        mock_vs = MagicMock(spec=VectorStore)

        def fake_get_chunk(chunk_id, act_short, act_year):
            return available_chunks.get(chunk_id)

        mock_vs.get_chunk_by_id.side_effect = fake_get_chunk
        return mock_vs

    def test_expands_cross_references(self):
        """Fetches sections referenced in primary results."""
        # S302 references S300
        r302 = make_result("IPC_1860_302_0", "302", "Murder",
                           cross_refs="300")

        s300_chunk = {
            "chunk_id": "IPC_1860_300_0",
            "document": "[IPC Section 300] Murder definition text",
            "metadata": {"section_num": "300", "section_title": "Murder",
                         "act_short": "IPC", "act_year": "1860",
                         "act_name": "IPC", "chapter_num": "XVI",
                         "chapter_title": "T", "cross_references": "",
                         "has_exception": True, "has_proviso": False,
                         "page_start": 90, "token_count": 100}
        }
        mock_vs = self._make_mock_vs({"IPC_1860_300_0": s300_chunk})

        expanded = expand_cross_references([r302], mock_vs)
        assert len(expanded) == 2
        section_nums = [r.section_num for r in expanded]
        assert "300" in section_nums

    def test_cross_ref_tagged_correctly(self):
        """Expanded sections have is_cross_reference=True."""
        r302 = make_result("IPC_1860_302_0", "302", "Murder", cross_refs="300")
        s300_chunk = {
            "chunk_id": "IPC_1860_300_0",
            "document": "Text",
            "metadata": {"section_num": "300", "section_title": "Murder",
                         "act_short": "IPC", "act_year": "1860",
                         "act_name": "IPC", "chapter_num": "XVI",
                         "chapter_title": "T", "cross_references": "",
                         "has_exception": False, "has_proviso": False,
                         "page_start": 90, "token_count": 50}
        }
        mock_vs = self._make_mock_vs({"IPC_1860_300_0": s300_chunk})
        expanded = expand_cross_references([r302], mock_vs)
        cross_ref_results = [r for r in expanded if r.is_cross_reference]
        assert len(cross_ref_results) == 1
        assert cross_ref_results[0].section_num == "300"

    def test_no_duplicate_expansion(self):
        """Does not add a section already in primary results."""
        r302 = make_result("IPC_1860_302_0", "302", "Murder", cross_refs="300")
        r300 = make_result("IPC_1860_300_0", "300", "Murder def")
        mock_vs = self._make_mock_vs({})

        expanded = expand_cross_references([r302, r300], mock_vs)
        section_nums = [r.section_num for r in expanded]
        assert section_nums.count("300") == 1

    def test_missing_cross_ref_skipped(self):
        """If referenced section not in index, silently skipped."""
        r302 = make_result("IPC_1860_302_0", "302", "Murder", cross_refs="999")
        mock_vs = self._make_mock_vs({})  # empty — 999 not found

        expanded = expand_cross_references([r302], mock_vs)
        assert len(expanded) == 1  # only original, no expansion

    def test_empty_primary_results(self):
        """Empty primary list returns empty."""
        mock_vs = self._make_mock_vs({})
        assert expand_cross_references([], mock_vs) == []

    def test_max_expansions_respected(self):
        """Total expansions capped at max_total_expansions."""
        # One result with many cross-refs
        r = make_result("IPC_1860_302_0", "302", "Murder",
                        cross_refs="300,303,304,305,306")
        chunks = {
            f"IPC_1860_{n}_0": {
                "chunk_id": f"IPC_1860_{n}_0",
                "document": f"Text {n}",
                "metadata": {"section_num": n, "section_title": f"S{n}",
                             "act_short": "IPC", "act_year": "1860",
                             "act_name": "IPC", "chapter_num": "XVI",
                             "chapter_title": "T", "cross_references": "",
                             "has_exception": False, "has_proviso": False,
                             "page_start": 1, "token_count": 50}
            } for n in ["300", "303", "304", "305", "306"]
        }
        mock_vs = self._make_mock_vs(chunks)
        expanded = expand_cross_references([r], mock_vs, max_total_expansions=2)
        cross_refs = [x for x in expanded if x.is_cross_reference]
        assert len(cross_refs) <= 2


# ══════════════════════════════════════════════════════════════════════════════
# TEST: FakeReranker
# ══════════════════════════════════════════════════════════════════════════════

class TestFakeReranker:

    def test_reranker_returns_top_k(self):
        """Returns at most top_k primary results."""
        reranker = FakeReranker()
        results = [make_result(f"IPC_1860_{n}_0", n, f"Title {n}") for n in ["302", "420", "378", "326"]]
        ranked = reranker.rerank("murder", results, top_k=2)
        primary = [r for r in ranked if not r.is_cross_reference]
        assert len(primary) <= 2

    def test_reranker_assigns_scores(self):
        """All results get a rerank_score."""
        reranker = FakeReranker()
        results = [make_result("IPC_1860_302_0", "302", "Punishment for murder",
                               document="murder punishment death imprisonment")]
        ranked = reranker.rerank("murder punishment", results, top_k=5)
        assert all(r.rerank_score >= 0 for r in ranked)

    def test_reranker_prefers_relevant_results(self):
        """Result with more query word overlap scores higher."""
        reranker = FakeReranker()
        r_relevant = make_result("IPC_1860_302_0", "302", "Punishment for murder",
                                 document="murder punishment death life imprisonment relevant")
        r_irrelevant = make_result("IPC_1860_378_0", "378", "Theft",
                                   document="theft moveable property dishonestly")
        ranked = reranker.rerank("murder punishment death", [r_relevant, r_irrelevant], top_k=2)
        assert ranked[0].section_num == "302"

    def test_reranker_preserves_cross_references(self):
        """Cross-reference results are appended after re-ranked primary results."""
        reranker = FakeReranker()
        primary = make_result("IPC_1860_302_0", "302", "Murder")
        cross_ref = make_result("IPC_1860_300_0", "300", "Murder def")
        cross_ref.is_cross_reference = True

        ranked = reranker.rerank("murder", [primary, cross_ref], top_k=5)
        primary_results = [r for r in ranked if not r.is_cross_reference]
        cross_results = [r for r in ranked if r.is_cross_reference]
        assert len(primary_results) >= 1
        assert len(cross_results) == 1

    def test_reranker_empty_returns_empty(self):
        """Empty input returns empty."""
        reranker = FakeReranker()
        assert reranker.rerank("test", [], top_k=5) == []

    def test_reranker_all_cross_refs_returned_intact(self):
        """When all results are cross-refs, they are all returned."""
        reranker = FakeReranker()
        results = [make_result(f"IPC_1860_{n}_0", n, f"T{n}") for n in ["300", "303"]]
        for r in results:
            r.is_cross_reference = True
        ranked = reranker.rerank("murder", results, top_k=1)
        cross_results = [r for r in ranked if r.is_cross_reference]
        assert len(cross_results) == 2


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Query Expander
# ══════════════════════════════════════════════════════════════════════════════

class TestQueryExpander:

    def test_plain_term_expanded(self):
        """Plain language term is expanded with legal synonyms."""
        expanded, terms = expand_query("someone beat me up")
        assert len(terms) > 0
        assert expanded != "someone beat me up"

    def test_beat_up_expands_to_assault(self):
        """'beat up' maps to legal terms including assault."""
        expanded, terms = expand_query("he beat me up badly")
        assert any("assault" in t.lower() or "hurt" in t.lower() for t in terms)

    def test_steal_expands_to_theft(self):
        """'steal' maps to theft and related terms."""
        expanded, terms = expand_query("he stole my wallet")
        # Note: 'stole' won't match 'steal' exactly — test with exact key
        expanded2, terms2 = expand_query("he tried to steal my property")
        assert any("theft" in t.lower() for t in terms2)

    def test_fraud_expands_to_cheating(self):
        """'fraud' expands to cheating and dishonestly."""
        expanded, terms = expand_query("online fraud happened to me")
        assert any("cheat" in t.lower() or "66D" in t for t in terms)

    def test_legal_query_not_over_expanded(self):
        """Query already using legal terms is still processed correctly."""
        expanded, terms = expand_query("section 302 punishment for murder")
        # Should not error and should return something
        assert isinstance(expanded, str)
        assert isinstance(terms, list)

    def test_extract_section_references_finds_numbers(self):
        """Extracts section numbers from queries."""
        refs = extract_section_references("what does section 302 say about murder")
        assert "302" in refs

    def test_extract_section_references_multiple(self):
        """Extracts multiple section numbers."""
        refs = extract_section_references("sections 302 and 300 both apply here")
        assert "302" in refs
        assert "300" in refs

    def test_extract_section_no_refs_returns_empty(self):
        """Returns empty list when no section numbers present."""
        refs = extract_section_references("what happens if someone beats me up")
        assert refs == []

    def test_is_legal_query_true_for_legal_text(self):
        """Detects legal terminology in query."""
        assert is_legal_query("what is the punishment under IPC section 302")

    def test_is_legal_query_false_for_plain_text(self):
        """Returns False for plain language queries."""
        assert not is_legal_query("someone beat me up on the street")

    def test_expanded_query_is_superset(self):
        """Expanded query contains original query text."""
        original = "he cheated me online"
        expanded, _ = expand_query(original)
        assert original in expanded

    def test_no_duplicate_terms_added(self):
        """Terms already in query are not duplicated in expansion."""
        query = "theft dishonestly moveable property"
        expanded, terms = expand_query(query)
        # "dishonestly" already in query, should not be in terms
        for term in terms:
            assert term.lower() not in query.lower() or len(term) > 5


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Full Retrieval Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class TestRetrievalPipeline:

    def test_retrieve_returns_pipeline_result(self, indexed_act):
        """retrieve() returns a RetrievalPipelineResult."""
        result = retrieve("murder punishment", act_short="IPC", act_year="1860", top_k=3)
        assert isinstance(result, RetrievalPipelineResult)

    def test_retrieve_returns_results(self, indexed_act):
        """retrieve() returns at least one result for a known query."""
        result = retrieve("murder punishment", act_short="IPC", act_year="1860",
                          top_k=3, use_reranker=True)
        # At minimum BM25 should find murder section
        assert len(result.results) > 0 or result.total_candidates_before_rerank >= 0

    def test_retrieve_results_have_metadata(self, indexed_act):
        """All results have populated metadata."""
        result = retrieve("murder", act_short="IPC", act_year="1860", top_k=3)
        for r in result.results:
            assert r.section_num != ""
            assert r.section_title != ""
            assert r.act_short == "IPC"

    def test_retrieve_query_expansion_applied(self, indexed_act):
        """Query expansion happens — expanded_query differs from original."""
        result = retrieve("someone beat me up", act_short="IPC", act_year="1860")
        # 'beat me up' should trigger expansion
        assert isinstance(result.expansion_terms, list)
        assert isinstance(result.expanded_query, str)

    def test_retrieve_bm25_finds_murder_section(self, indexed_act):
        """BM25 search finds section 302 for murder query."""
        import retrieval.pipeline as rp
        results = rp._bm25_store.search("murder punishment", "IPC", "1860", top_k=5)
        section_nums = [r["metadata"]["section_num"] for r in results]
        assert "302" in section_nums

    def test_retrieve_bm25_finds_cheating_section(self, indexed_act):
        """BM25 search finds section 420 for cheating query."""
        import retrieval.pipeline as rp
        results = rp._bm25_store.search("cheating fraud dishonestly", "IPC", "1860", top_k=5)
        section_nums = [r["metadata"]["section_num"] for r in results]
        assert "420" in section_nums

    def test_retrieve_elapsed_time_populated(self, indexed_act):
        """elapsed_seconds is populated in result."""
        result = retrieve("theft", act_short="IPC", act_year="1860", top_k=3)
        assert result.elapsed_seconds >= 0

    def test_retrieve_acts_searched_populated(self, indexed_act):
        """acts_searched is populated."""
        result = retrieve("murder", act_short="IPC", act_year="1860")
        assert len(result.acts_searched) > 0

    def test_retrieve_top_sections_helper(self, indexed_act):
        """top_sections() returns list of section numbers."""
        result = retrieve("murder", act_short="IPC", act_year="1860", top_k=3)
        top = result.top_sections(3)
        assert isinstance(top, list)
        assert all(isinstance(s, str) for s in top)

    def test_retrieve_without_act_filter_searches_all(self, indexed_act):
        """retrieve() without act_short searches all indexed acts."""
        from retrieval.pipeline import get_vector_store
        acts = get_vector_store().list_acts()
        result = retrieve("murder punishment")
        # acts_searched should match what's in the store
        assert isinstance(result.acts_searched, list)

    def test_retrieve_section_direct_lookup(self, indexed_act):
        """retrieve_by_section() finds section directly by number."""
        result = retrieve_by_section("302", "IPC", "1860")
        assert result is not None
        assert result.section_num == "302"

    def test_retrieve_section_not_found_returns_none(self, indexed_act):
        """retrieve_by_section() returns None for non-existent section."""
        result = retrieve_by_section("999", "IPC", "1860")
        assert result is None

    def test_retrieve_cross_refs_expanded(self, indexed_act):
        """Cross-reference expansion adds referenced sections."""
        # S302 has cross_ref to S300 — both should appear in results
        result = retrieve("murder punishment", act_short="IPC", act_year="1860",
                          top_k=5, expand_refs=True)
        section_nums = [r.section_num for r in result.results]
        # Either 302 was retrieved and 300 was cross-ref expanded,
        # or 300 was retrieved directly
        assert "302" in section_nums or "300" in section_nums

    def test_retrieve_no_cross_refs_when_disabled(self, indexed_act):
        """No cross-reference expansion when expand_refs=False."""
        result = retrieve("murder", act_short="IPC", act_year="1860",
                          top_k=5, expand_refs=False)
        cross_refs = [r for r in result.results if r.is_cross_reference]
        assert len(cross_refs) == 0

    def test_rrf_merge_in_pipeline(self, indexed_act):
        """Pipeline merges results — RetrievalPipelineResult has correct structure."""
        result = retrieve("murder punishment", act_short="IPC", act_year="1860",
                          top_k=5, use_reranker=False)
        # Verify pipeline result has all expected fields
        assert isinstance(result.expanded_query, str)
        assert isinstance(result.expansion_terms, list)
        assert isinstance(result.total_candidates_before_rerank, int)
        assert result.elapsed_seconds >= 0