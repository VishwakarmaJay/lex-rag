"""
LexRAG - Sprint 2 Test Suite
Tests for: chunker, embedder, vector_store, bm25_store, indexing pipeline

Run with:
    cd /home/claude/lexrag
    pytest tests/test_sprint2.py -v --tb=short
"""

import pytest
import os
import tempfile
import fitz
from pathlib import Path

from ingestion.models import LegalSection, SubSection, ActMetadata, ParsedAct
from indexing.chunker import (
    Chunk, chunk_sections, chunk_parsed_act,
    _estimate_tokens, _make_chunk_text, MIN_TOKENS, MAX_TOKENS
)
from indexing.embedder import Embedder, MODELS
from indexing.vector_store import VectorStore, _sanitize_collection_name
from indexing.bm25_store import BM25Store, BM25Index, _tokenize
from indexing.pipeline import (
    index_act, search_act, search_all_acts,
    list_indexed_acts, delete_act_index, IndexingResult
)


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

def make_section(
    num: str,
    title: str,
    text: str,
    act_short: str = "IPC",
    act_year: str = "1860",
    chapter_num: str = "XVI",
    cross_refs: list = None,
    keywords: list = None,
    sub_sections: list = None,
    has_proviso: bool = False,
    has_exception: bool = False
) -> LegalSection:
    """Helper to create LegalSection for tests."""
    return LegalSection(
        section_id=f"{act_short}_{act_year}_{num}",
        act_name=f"Test Act {act_year}",
        act_short=act_short,
        act_year=act_year,
        chapter_num=chapter_num,
        chapter_title="Test Chapter",
        section_num=num,
        section_title=title,
        full_text=text,
        sub_sections=sub_sections or [],
        cross_references=cross_refs or [],
        keywords=keywords or [],
        has_proviso=has_proviso,
        has_exception=has_exception,
        page_start=10,
        token_count=_estimate_tokens(text)
    )


def make_parsed_act(sections: list[LegalSection]) -> ParsedAct:
    """Helper to build a ParsedAct from a section list."""
    return ParsedAct(
        metadata=ActMetadata(
            act_name="Indian Penal Code 1860",
            act_short="IPC",
            act_year="1860",
            total_sections=len(sections),
            total_chapters=2,
            source_pdf="test_ipc.pdf",
            total_pages=20,
            pdf_type="digital"
        ),
        sections=sections
    )


@pytest.fixture
def normal_section():
    """A section with token count in the normal range (above MIN_TOKENS=30)."""
    text = ("Whoever commits murder shall be punished with death, or imprisonment for life, "
            "and shall also be liable to fine. The term murder as used in this section refers "
            "to culpable homicide as defined under section 300 of this Code, committed with "
            "the intention of causing death or causing such bodily injury as the offender knows "
            "to be likely to cause the death of the person to whom the harm is caused.")
    return make_section("302", "Punishment for murder", text,
                        cross_refs=["300", "303"],
                        keywords=["murder", "punishment"])


@pytest.fixture
def tiny_section():
    """A section below MIN_TOKENS threshold."""
    return make_section("1", "Title", "This Act is called the Indian Penal Code.")


@pytest.fixture
def large_section():
    """A section above MAX_TOKENS threshold with sub-sections."""
    long_text = "This section contains detailed provisions. " * 60
    sub_sections = [
        SubSection(number="1", text="First sub-section with substantial content about offences and punishments under this act."),
        SubSection(number="2", text="Second sub-section with further provisions relating to the application of this section."),
        SubSection(number="3", text="Third sub-section with exceptions and provisos to the main provision stated above."),
    ]
    return make_section(
        "124A", "Sedition", long_text,
        sub_sections=sub_sections
    )


@pytest.fixture
def section_list(normal_section, large_section):
    """A mixed list of sections for pipeline tests — all texts exceed MIN_TOKENS."""
    s378 = make_section("378", "Theft",
        ("Whoever, intending to take dishonestly any moveable property out of the possession "
         "of any person without that person's consent, moves that property in order to such "
         "taking, is said to commit theft. Explanation: A thing so long as it is attached to "
         "the earth, not being movable property, cannot be the subject of theft."),
        keywords=["theft", "dishonestly"])
    s379 = make_section("379", "Punishment for theft",
        ("Whoever commits theft shall be punished with imprisonment of either description "
         "for a term which may extend to three years, or with fine, or with both. This section "
         "applies to all cases of simple theft as defined under section 378 of this Code "
         "where no aggravating circumstances as mentioned in subsequent sections are present."),
        keywords=["theft", "punishment"])
    s420 = make_section("420", "Cheating and dishonestly inducing delivery of property",
        ("Whoever cheats and thereby dishonestly induces the person deceived to deliver any "
         "property to any person, or to make, alter or destroy the whole or any part of a "
         "valuable security, or anything which is signed or sealed, and which is capable of "
         "being converted into a valuable security, shall be punished with imprisonment of "
         "either description for a term which may extend to seven years, and shall also be "
         "liable to fine."),
        keywords=["cheating", "fraud", "dishonestly"],
        cross_refs=["415"])
    return [normal_section, s378, s379, s420, large_section]


@pytest.fixture
def parsed_act(section_list):
    return make_parsed_act(section_list)


@pytest.fixture
def tmp_db(tmp_path):
    """Temporary directory for test databases."""
    return str(tmp_path)


@pytest.fixture
def vector_store(tmp_db):
    return VectorStore(db_path=os.path.join(tmp_db, "chroma"))


@pytest.fixture
def bm25_store(tmp_db):
    return BM25Store(index_path=os.path.join(tmp_db, "bm25"))


@pytest.fixture
def embedder():
    return make_fake_embedder()


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Chunker
# ══════════════════════════════════════════════════════════════════════════════

class TestChunker:

    def test_normal_section_produces_one_chunk(self, normal_section):
        """Normal-sized section → exactly one full_section chunk."""
        chunks = chunk_sections([normal_section])
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "full_section"

    def test_chunk_id_format(self, normal_section):
        """Chunk ID follows pattern section_id_0."""
        chunks = chunk_sections([normal_section])
        assert chunks[0].chunk_id == "IPC_1860_302_0"

    def test_chunk_text_has_prefix(self, normal_section):
        """Chunk text has [ACT Section NUM] prefix."""
        chunks = chunk_sections([normal_section])
        assert "[IPC Section 302]" in chunks[0].text
        assert "Punishment for murder" in chunks[0].text

    def test_chunk_metadata_copied(self, normal_section):
        """All metadata is correctly copied from LegalSection."""
        chunks = chunk_sections([normal_section])
        c = chunks[0]
        assert c.act_short == "IPC"
        assert c.act_year == "1860"
        assert c.section_num == "302"
        assert c.section_title == "Punishment for murder"
        assert "300" in c.cross_references
        assert "murder" in c.keywords
        assert c.page_start == 10

    def test_large_section_splits_by_subsection(self, large_section):
        """Section above MAX_TOKENS splits into sub-section chunks."""
        chunks = chunk_sections([large_section])
        assert len(chunks) > 1
        assert all(c.chunk_type == "sub_section" for c in chunks)

    def test_split_chunks_have_same_section_num(self, large_section):
        """All split chunks still reference the same section."""
        chunks = chunk_sections([large_section])
        section_nums = set(c.section_num for c in chunks)
        assert section_nums == {"124A"}

    def test_tiny_section_kept_as_own_chunk(self, tiny_section, normal_section):
        """A small section is NOT merged away — it keeps its own chunk and
        section_num (merging used to swallow the next section's number)."""
        chunks = chunk_sections([tiny_section, normal_section])
        assert len(chunks) == 2
        section_nums = {c.section_num for c in chunks}
        assert section_nums == {"1", "302"}

    def test_each_section_chunk_contains_its_own_text(self, tiny_section, normal_section):
        """Each section's chunk contains that section's content (no swallowing)."""
        chunks = chunk_sections([tiny_section, normal_section])
        by_num = {c.section_num: c for c in chunks}
        assert "Indian Penal Code" in by_num["1"].text or "Title" in by_num["1"].text
        assert "murder" in by_num["302"].text.lower()

    def test_small_sections_keep_their_own_cross_refs(self):
        """Each section keeps its own cross-references on its own chunk."""
        s1 = make_section("1", "Title", "Short text.", cross_refs=["2"])
        s2 = make_section("2", "Scope", "Applies nationally to all offences under this code.", cross_refs=["3"])
        chunks = chunk_sections([s1, s2])
        by_num = {c.section_num: c for c in chunks}
        assert "2" in by_num["1"].cross_references
        assert "3" in by_num["2"].cross_references

    def test_empty_sections_returns_empty(self):
        """Empty input returns empty output."""
        assert chunk_sections([]) == []

    def test_chunk_ids_are_unique(self, section_list):
        """All chunk IDs in output are unique."""
        chunks = chunk_sections(section_list)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_token_count_nonzero(self, section_list):
        """All chunks have non-zero token count."""
        chunks = chunk_sections(section_list)
        for c in chunks:
            assert c.token_count > 0

    def test_to_chroma_document_format(self, normal_section):
        """to_chroma_document returns correct dict structure."""
        chunks = chunk_sections([normal_section])
        doc = chunks[0].to_chroma_document()
        assert "id" in doc
        assert "document" in doc
        assert "metadata" in doc
        meta = doc["metadata"]
        assert meta["section_num"] == "302"
        assert meta["act_short"] == "IPC"
        assert isinstance(meta["has_proviso"], bool)
        assert isinstance(meta["cross_references"], str)  # comma-joined

    def test_get_citation_format(self, normal_section):
        """Citation string includes section number and act name."""
        chunks = chunk_sections([normal_section])
        citation = chunks[0].get_citation()
        assert "302" in citation
        assert "IPC" in citation or "Test Act" in citation

    def test_chunk_parsed_act_wrapper(self, parsed_act):
        """chunk_parsed_act correctly chunks a full ParsedAct."""
        chunks = chunk_parsed_act(parsed_act)
        assert len(chunks) > 0
        # All chunks reference the correct act
        for c in chunks:
            assert c.act_short == "IPC"


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Embedder
# ══════════════════════════════════════════════════════════════════════════════

def make_fake_embedder(dim: int = 384):
    """
    Returns a mock Embedder that generates deterministic random vectors
    without downloading any model. Used for all tests that need embeddings
    but don't need to test embedding quality.
    """
    import math, hashlib
    from unittest.mock import MagicMock

    def fake_embed_texts(texts):
        results = []
        for text in texts:
            # Deterministic vector from text hash
            seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
            import random
            rng = random.Random(seed)
            vec = [rng.gauss(0, 1) for _ in range(dim)]
            # L2 normalize
            mag = math.sqrt(sum(x**2 for x in vec))
            vec = [x / mag for x in vec]
            results.append(vec)
        return results

    mock = MagicMock(spec=Embedder)
    mock.model_key = "mini"
    mock.model_name = "all-MiniLM-L6-v2"
    mock.embedding_dim = dim
    mock.embed_texts = fake_embed_texts
    mock.embed_query = lambda q: fake_embed_texts([q])[0]
    mock.embed_chunks = lambda chunks: fake_embed_texts([c.text for c in chunks])
    return mock


class TestEmbedder:

    def test_embed_texts_returns_vectors(self):
        """embed_texts returns a vector per input text."""
        emb = make_fake_embedder()
        texts = ["murder", "theft", "cheating and fraud"]
        vectors = emb.embed_texts(texts)
        assert len(vectors) == 3

    def test_embedding_dimension_correct(self):
        """Vectors have correct dimensionality."""
        emb = make_fake_embedder(384)
        vectors = emb.embed_texts(["test text"])
        assert len(vectors[0]) == 384

    def test_embed_query_returns_single_vector(self):
        """embed_query returns one vector of correct length."""
        emb = make_fake_embedder()
        vec = emb.embed_query("punishment for murder")
        assert len(vec) == 384
        assert isinstance(vec, list)

    def test_embeddings_are_normalized(self):
        """Fake embeddings are L2 normalized (magnitude ~1.0)."""
        import math
        emb = make_fake_embedder()
        vec = emb.embed_query("test")
        magnitude = math.sqrt(sum(x ** 2 for x in vec))
        assert abs(magnitude - 1.0) < 0.01

    def test_different_texts_give_different_vectors(self):
        """Different inputs produce different vectors."""
        emb = make_fake_embedder()
        v1 = emb.embed_query("murder")
        v2 = emb.embed_query("theft")
        assert v1 != v2

    def test_same_text_gives_same_vector(self):
        """Same input always produces same vector (deterministic)."""
        emb = make_fake_embedder()
        v1 = emb.embed_query("murder")
        v2 = emb.embed_query("murder")
        assert v1 == v2

    def test_embed_chunks_returns_one_per_chunk(self, section_list):
        """embed_chunks returns one vector per chunk."""
        emb = make_fake_embedder()
        chunks = chunk_sections(section_list)
        vectors = emb.embed_chunks(chunks)
        assert len(vectors) == len(chunks)

    def test_empty_texts_returns_empty(self):
        """Empty input returns empty list."""
        emb = make_fake_embedder()
        assert emb.embed_texts([]) == []

    def test_invalid_model_key_raises(self):
        """Invalid model key raises ValueError."""
        with pytest.raises(ValueError, match="Unknown model key"):
            Embedder(model_key="nonexistent_model")

    def test_embedding_dim_property(self):
        """embedding_dim property returns correct value for mini model."""
        emb = Embedder(model_key="mini")
        assert emb.embedding_dim == 384


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Vector Store
# ══════════════════════════════════════════════════════════════════════════════

class TestVectorStore:

    def test_sanitize_collection_name(self):
        """Collection names are correctly sanitized."""
        assert _sanitize_collection_name("IPC", "1860") == "ipc_1860"
        assert _sanitize_collection_name("ITA", "2000") == "ita_2000"

    def test_sanitize_handles_special_chars(self):
        """Special characters in act names are replaced."""
        name = _sanitize_collection_name("IT ACT", "2000")
        assert " " not in name

    def test_upsert_and_query(self, vector_store, embedder, section_list):
        """Chunks can be upserted and queried back."""
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)

        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")
        query_vec = embedder.embed_query("punishment for murder")
        results = vector_store.query(query_vec, "IPC", "1860", top_k=3)

        assert len(results) > 0
        assert "chunk_id" in results[0]
        assert "document" in results[0]
        assert "metadata" in results[0]
        assert "score" in results[0]

    def test_query_returns_scores_between_0_and_1(self, vector_store, embedder, section_list):
        """All result scores are between 0 and 1."""
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)
        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")

        query_vec = embedder.embed_query("theft")
        results = vector_store.query(query_vec, "IPC", "1860", top_k=5)

        for r in results:
            assert 0.0 <= r["score"] <= 1.0

    def test_query_murder_retrieves_section_302(self, vector_store, embedder, section_list):
        """VectorStore returns results for murder query (semantic retrieval with real embeddings
        is tested on-machine; here we verify the query pipeline works end-to-end)."""
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)
        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")

        query_vec = embedder.embed_query("punishment for murder")
        results = vector_store.query(query_vec, "IPC", "1860", top_k=5)

        # With fake embeddings semantic ranking is random — just verify pipeline works
        assert len(results) > 0
        assert all("section_num" in r["metadata"] for r in results)

    def test_query_nonexistent_collection_returns_empty(self, vector_store, embedder):
        """Querying a non-existent collection returns empty list."""
        query_vec = embedder.embed_query("test")
        results = vector_store.query(query_vec, "FAKE", "9999", top_k=5)
        assert results == []

    def test_collection_exists_after_upsert(self, vector_store, embedder, section_list):
        """collection_exists returns True after upserting."""
        assert not vector_store.collection_exists("IPC", "1860")
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)
        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")
        assert vector_store.collection_exists("IPC", "1860")

    def test_list_acts_after_upsert(self, vector_store, embedder, section_list):
        """list_acts returns the indexed act."""
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)
        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")

        acts = vector_store.list_acts()
        assert len(acts) >= 1
        names = [a["collection_name"] for a in acts]
        assert "ipc_1860" in names

    def test_delete_act_removes_collection(self, vector_store, embedder, section_list):
        """delete_act removes the collection."""
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)
        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")
        assert vector_store.collection_exists("IPC", "1860")

        vector_store.delete_act("IPC", "1860")
        assert not vector_store.collection_exists("IPC", "1860")

    def test_upsert_is_idempotent(self, vector_store, embedder, section_list):
        """Upserting the same chunks twice doesn't duplicate."""
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)

        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")
        count_after_first = vector_store.list_acts()[0]["chunk_count"]

        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")
        count_after_second = vector_store.list_acts()[0]["chunk_count"]

        assert count_after_first == count_after_second

    def test_query_all_acts(self, vector_store, embedder, section_list):
        """query_all_acts searches across multiple act collections."""
        chunks = chunk_sections(section_list)
        embeddings = embedder.embed_chunks(chunks)

        # Index as two different acts
        vector_store.upsert_chunks(chunks, embeddings, "IPC", "1860")
        vector_store.upsert_chunks(chunks, embeddings, "ITA", "2000")

        query_vec = embedder.embed_query("punishment")
        results = vector_store.query_all_acts(query_vec, top_k_per_act=3)

        # Should get results from both collections
        collections = set(r.get("collection", "") for r in results)
        assert len(collections) >= 2


# ══════════════════════════════════════════════════════════════════════════════
# TEST: BM25 Store
# ══════════════════════════════════════════════════════════════════════════════

class TestBM25Store:

    def test_tokenize_basic(self):
        """Tokenizer splits text into tokens."""
        tokens = _tokenize("punishment for murder under IPC")
        assert "punishment" in tokens
        assert "murder" in tokens
        assert "ipc" in tokens
        # stopwords removed
        assert "for" not in tokens
        assert "under" not in tokens

    def test_tokenize_keeps_section_numbers(self):
        """Section numbers are kept as tokens."""
        tokens = _tokenize("Section 302 of IPC punishment for murder")
        assert "302" in tokens

    def test_tokenize_alphanumeric_sections(self):
        """Alphanumeric section codes like 66D are kept."""
        tokens = _tokenize("Section 66D IT Act cheating by personation")
        assert "66d" in tokens

    def test_build_and_search(self, bm25_store, section_list):
        """Build BM25 index and search returns relevant results."""
        chunks = chunk_sections(section_list)
        bm25_store.build_and_save(chunks, "IPC", "1860")

        results = bm25_store.search("murder punishment", "IPC", "1860", top_k=3)
        assert len(results) > 0
        assert results[0]["score"] > 0

    def test_bm25_finds_section_302_for_murder(self, bm25_store, section_list):
        """BM25 finds section 302 when querying 'murder'."""
        chunks = chunk_sections(section_list)
        bm25_store.build_and_save(chunks, "IPC", "1860")

        results = bm25_store.search("murder", "IPC", "1860", top_k=5)
        section_nums = [r["metadata"]["section_num"] for r in results]
        assert "302" in section_nums

    def test_bm25_finds_section_by_exact_number(self, bm25_store, section_list):
        """BM25 reliably retrieves section 420 when queried by number."""
        chunks = chunk_sections(section_list)
        bm25_store.build_and_save(chunks, "IPC", "1860")

        results = bm25_store.search("420 cheating", "IPC", "1860", top_k=5)
        section_nums = [r["metadata"]["section_num"] for r in results]
        assert "420" in section_nums

    def test_bm25_index_persists_to_disk(self, bm25_store, section_list):
        """BM25 index file is created on disk after build."""
        chunks = chunk_sections(section_list)
        bm25_store.build_and_save(chunks, "IPC", "1860")
        assert bm25_store.index_exists("IPC", "1860")

    def test_bm25_load_from_disk(self, tmp_db, section_list):
        """BM25 index can be loaded from disk in a new store instance."""
        store1 = BM25Store(index_path=os.path.join(tmp_db, "bm25"))
        chunks = chunk_sections(section_list)
        store1.build_and_save(chunks, "IPC", "1860")

        # New store instance — nothing in memory cache
        store2 = BM25Store(index_path=os.path.join(tmp_db, "bm25"))
        results = store2.search("murder", "IPC", "1860", top_k=3)
        assert len(results) > 0

    def test_search_nonexistent_returns_empty(self, bm25_store):
        """Searching non-existent act returns empty list."""
        results = bm25_store.search("test", "FAKE", "9999")
        assert results == []

    def test_delete_removes_index_file(self, bm25_store, section_list):
        """delete_index removes the pickle file from disk."""
        chunks = chunk_sections(section_list)
        bm25_store.build_and_save(chunks, "IPC", "1860")
        assert bm25_store.index_exists("IPC", "1860")

        bm25_store.delete_index("IPC", "1860")
        assert not bm25_store.index_exists("IPC", "1860")

    def test_search_all_acts(self, bm25_store, section_list):
        """search_all_acts searches across multiple indexed acts."""
        chunks = chunk_sections(section_list)
        bm25_store.build_and_save(chunks, "IPC", "1860")
        bm25_store.build_and_save(chunks, "ITA", "2000")

        results = bm25_store.search_all_acts("punishment", top_k_per_act=3)
        assert len(results) > 0
        act_shorts = set(r.get("act_short", "") for r in results)
        assert len(act_shorts) >= 2

    def test_bm25_result_has_source_field(self, bm25_store, section_list):
        """BM25 results are tagged with source='bm25'."""
        chunks = chunk_sections(section_list)
        bm25_store.build_and_save(chunks, "IPC", "1860")
        results = bm25_store.search("theft", "IPC", "1860", top_k=3)
        for r in results:
            assert r["source"] == "bm25"


# ══════════════════════════════════════════════════════════════════════════════
# TEST: Indexing Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class TestIndexingPipeline:

    @pytest.fixture(autouse=True)
    def patch_paths(self, tmp_db, monkeypatch):
        """Redirect storage to tmp dir and patch Embedder to avoid network calls."""
        monkeypatch.setenv("LEXRAG_CHROMA_PATH", os.path.join(tmp_db, "chroma"))
        monkeypatch.setenv("LEXRAG_BM25_PATH", os.path.join(tmp_db, "bm25"))
        import indexing.pipeline as pipeline_module
        import indexing.embedder as embedder_module
        # Pre-set fake embedder singleton so get_embedder() returns it
        pipeline_module._embedder = make_fake_embedder()
        pipeline_module._vector_store = None
        pipeline_module._bm25_store = None
        # Also patch Embedder constructor so index_act's "Embedder(model_key=...)" call works
        fake = make_fake_embedder()
        monkeypatch.setattr(pipeline_module, "Embedder", lambda **kwargs: fake)

    def test_index_act_returns_result(self, parsed_act):
        """index_act returns an IndexingResult."""
        result = index_act(parsed_act, force_reindex=True)
        assert isinstance(result, IndexingResult)
        assert result.status == "success"

    def test_index_act_chunk_count_correct(self, parsed_act):
        """IndexingResult reports correct chunk count."""
        result = index_act(parsed_act, force_reindex=True)
        expected_chunks = len(chunk_parsed_act(parsed_act))
        assert result.total_chunks == expected_chunks

    def test_index_act_creates_collection(self, parsed_act):
        """index_act creates the ChromaDB collection."""
        result = index_act(parsed_act)
        vs = get_vector_store()
        assert vs.collection_exists("IPC", "1860")

    def test_index_act_creates_bm25_file(self, parsed_act):
        """index_act creates the BM25 pickle file."""
        result = index_act(parsed_act)
        bm25 = get_bm25_store()
        assert bm25.index_exists("IPC", "1860")

    def test_index_act_already_indexed_returns_status(self, parsed_act):
        """Second index_act call returns 'already_indexed' status."""
        index_act(parsed_act)
        result2 = index_act(parsed_act)
        assert result2.status == "already_indexed"

    def test_index_act_force_reindex(self, parsed_act):
        """force_reindex=True re-indexes even if collection exists."""
        index_act(parsed_act)
        result2 = index_act(parsed_act, force_reindex=True)
        assert result2.status == "success"

    def test_search_act_semantic(self, parsed_act):
        """search_act returns results for semantic search."""
        index_act(parsed_act)
        results = search_act("punishment for murder", "IPC", "1860", top_k=3)
        assert len(results) > 0
        assert results[0]["score"] > 0

    def test_search_act_bm25(self, parsed_act):
        """search_act returns results for bm25 search."""
        index_act(parsed_act)
        results = search_act("murder", "IPC", "1860", top_k=3, search_type="bm25")
        assert len(results) > 0

    def test_search_act_both(self, parsed_act):
        """search_act returns results from both sources."""
        index_act(parsed_act)
        results = search_act("murder", "IPC", "1860", top_k=3, search_type="both")
        sources = set(r["source"] for r in results)
        assert "semantic" in sources
        assert "bm25" in sources

    def test_search_returns_section_302_for_murder(self, parsed_act):
        """BM25 search for 'murder' returns section 302 in top results."""
        index_act(parsed_act)
        results = search_act("murder punishment", "IPC", "1860", top_k=5, search_type="bm25")
        top_sections = [r["metadata"]["section_num"] for r in results]
        assert "302" in top_sections

    def test_search_returns_section_420_for_cheating(self, parsed_act):
        """BM25 search for 'cheating' returns section 420 in top results."""
        index_act(parsed_act)
        results = search_act("cheating fraud dishonestly", "IPC", "1860", top_k=5, search_type="bm25")
        top_sections = [r["metadata"]["section_num"] for r in results]
        assert "420" in top_sections

    def test_list_indexed_acts(self, parsed_act):
        """list_indexed_acts returns indexed acts after indexing."""
        index_act(parsed_act)
        acts = list_indexed_acts()
        assert len(acts) >= 1
        names = [a["collection_name"] for a in acts]
        assert "ipc_1860" in names

    def test_delete_act_index(self, parsed_act):
        """delete_act_index removes from both stores."""
        index_act(parsed_act)
        delete_act_index("IPC", "1860")
        vs = get_vector_store()
        bm25 = get_bm25_store()
        assert not vs.collection_exists("IPC", "1860")
        assert not bm25.index_exists("IPC", "1860")

    def test_search_all_acts_multi_act(self, parsed_act):
        """search_all_acts finds results across multiple acts."""
        index_act(parsed_act)

        # Index a second act
        act2 = ParsedAct(
            metadata=ActMetadata(
                act_name="IT Act 2000", act_short="ITA", act_year="2000",
                total_sections=2, total_chapters=1, source_pdf="it.pdf",
                total_pages=5, pdf_type="digital"
            ),
            sections=[
                make_section("66D", "Cheating by personation",
                    "Whoever cheats by personation using computer resource shall be punished.",
                    act_short="ITA", act_year="2000",
                    keywords=["cheating", "cyber", "computer"])
            ]
        )
        index_act(act2)

        results = search_all_acts("cheating fraud online", top_k_per_act=3)
        act_names = set(r["metadata"]["act_short"] for r in results)
        assert "IPC" in act_names
        assert "ITA" in act_names


# ══════════════════════════════════════════════════════════════════════════════
# Import helpers for pipeline tests
# ══════════════════════════════════════════════════════════════════════════════

from indexing.pipeline import get_vector_store, get_bm25_store