"""
LexRAG - Retrieval Pipeline (Sprint 3)
Full hybrid retrieval: expand → search → merge → expand cross-refs → rerank

Usage:
    from retrieval.pipeline import retrieve

    results = retrieve(
        query="someone beat me up with a rod",
        act_short="IPC",
        act_year="1860",
        top_k=5
    )
    for r in results:
        print(r.section_num, r.section_title, r.rrf_score)
"""

import time
from dataclasses import dataclass
from loguru import logger

from indexing.embedder import Embedder
from indexing.vector_store import VectorStore
from indexing.bm25_store import BM25Store
from retrieval.merger import RetrievalResult, reciprocal_rank_fusion, deduplicate_results
from retrieval.cross_ref_expander import expand_cross_references
from retrieval.reranker import FakeReranker, Reranker
from retrieval.query_expander import expand_query, extract_section_references

# ── Storage paths (same as indexing pipeline) ─────────────────────────────────
import os
CHROMA_DB_PATH = os.environ.get("LEXRAG_CHROMA_PATH", "./data/chroma_db")
BM25_INDEX_PATH = os.environ.get("LEXRAG_BM25_PATH", "./data/bm25_indexes")

# ── Singletons ────────────────────────────────────────────────────────────────
_embedder: Embedder | None = None
_vector_store: VectorStore | None = None
_bm25_store: BM25Store | None = None
_reranker = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(model_key=os.environ.get("LEXRAG_EMBED_MODEL", "mini"))
    return _embedder


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(db_path=CHROMA_DB_PATH)
    return _vector_store


def get_bm25_store() -> BM25Store:
    global _bm25_store
    if _bm25_store is None:
        _bm25_store = BM25Store(index_path=BM25_INDEX_PATH)
    return _bm25_store


def get_reranker():
    global _reranker
    if _reranker is None:
        if os.environ.get("LEXRAG_RERANKER", "fake").lower() == "real":
            _reranker = Reranker()
        else:
            _reranker = FakeReranker()
    return _reranker


@dataclass
class RetrievalPipelineResult:
    """Full output of one retrieval run, including diagnostics."""
    query: str
    expanded_query: str
    expansion_terms: list[str]
    results: list[RetrievalResult]
    elapsed_seconds: float
    acts_searched: list[str]
    total_candidates_before_rerank: int

    def top_sections(self, n: int = 3) -> list[str]:
        return [r.section_num for r in self.results[:n]]


def retrieve(
    query: str,
    act_short: str | None = None,
    act_year: str | None = None,
    top_k: int = 5,
    semantic_top_k: int = 10,
    bm25_top_k: int = 10,
    expand_refs: bool = True,
    use_reranker: bool = True,
) -> RetrievalPipelineResult:
    """
    Full Sprint 3 hybrid retrieval pipeline.

    Steps:
    1. Expand query with legal synonyms
    2. Semantic search (vector store)
    3. BM25 keyword search
    4. Merge with Reciprocal Rank Fusion
    5. Expand cross-references
    6. Re-rank with cross-encoder (or FakeReranker in tests)
    7. Return top_k final results

    Args:
        query: Plain language user query
        act_short: Search a specific act (None = search all acts)
        act_year: Required if act_short is provided
        top_k: Final number of results to return
        semantic_top_k: Candidates from semantic search
        bm25_top_k: Candidates from BM25 search
        expand_refs: Whether to expand cross-references
        use_reranker: Whether to apply cross-encoder re-ranking

    Returns:
        RetrievalPipelineResult with results and diagnostics
    """
    start = time.time()

    logger.info(f"Retrieval: '{query[:80]}{'...' if len(query) > 80 else ''}'")

    # ── Step 1: Query expansion ───────────────────────────────────────────────
    expanded_query, expansion_terms = expand_query(query)

    # Check for explicit section references — if user asks for a specific section,
    # add it to the BM25 query to guarantee retrieval
    section_refs = extract_section_references(query)
    if section_refs:
        expanded_query += " " + " ".join(section_refs)
        logger.info(f"Explicit section refs detected: {section_refs}")

    # ── Step 2: Semantic search ───────────────────────────────────────────────
    embedder = get_embedder()
    vs = get_vector_store()
    bm25 = get_bm25_store()

    query_embedding = embedder.embed_query(expanded_query)

    if act_short and act_year:
        semantic_results = vs.query(
            query_embedding, act_short, act_year, top_k=semantic_top_k
        )
        bm25_results = bm25.search(
            expanded_query, act_short, act_year, top_k=bm25_top_k
        )
        acts_searched = [f"{act_short}_{act_year}"]
    else:
        semantic_results = vs.query_all_acts(
            query_embedding, top_k_per_act=semantic_top_k
        )
        bm25_results = bm25.search_all_acts(
            expanded_query, top_k_per_act=bm25_top_k
        )
        acts_searched = [a["collection_name"] for a in vs.list_acts()]

    logger.info(
        f"Retrieved: {len(semantic_results)} semantic, "
        f"{len(bm25_results)} BM25"
    )

    # ── Step 3: RRF merge ─────────────────────────────────────────────────────
    merged = reciprocal_rank_fusion(semantic_results, bm25_results)
    merged = deduplicate_results(merged)
    total_candidates = len(merged)

    # ── Step 4: Cross-reference expansion ────────────────────────────────────
    if expand_refs:
        merged = expand_cross_references(
            primary_results=merged,
            vector_store=vs,
            max_refs_per_result=2,
            max_total_expansions=4
        )

    # ── Step 5: Re-rank ───────────────────────────────────────────────────────
    if use_reranker and merged:
        reranker = get_reranker()
        merged = reranker.rerank(query, merged, top_k=top_k)
    else:
        merged = merged[:top_k]

    elapsed = time.time() - start

    logger.info(
        f"Retrieval complete in {elapsed:.2f}s: "
        f"{len(merged)} results returned "
        f"(top sections: {[r.section_num for r in merged[:3]]})"
    )

    return RetrievalPipelineResult(
        query=query,
        expanded_query=expanded_query,
        expansion_terms=expansion_terms,
        results=merged,
        elapsed_seconds=elapsed,
        acts_searched=acts_searched,
        total_candidates_before_rerank=total_candidates
    )


def retrieve_by_section(
    section_num: str,
    act_short: str,
    act_year: str
) -> RetrievalResult | None:
    """
    Direct section lookup by number — deterministic, bypasses all search.
    Used when user explicitly asks "what is section 302?"
    """
    vs = get_vector_store()
    chunk_id = f"{act_short}_{act_year}_{section_num}_0"
    chunk = vs.get_chunk_by_id(chunk_id, act_short, act_year)

    if chunk:
        return RetrievalResult(
            chunk_id=chunk["chunk_id"],
            document=chunk["document"],
            metadata=chunk["metadata"],
            rrf_score=1.0,
            sources=["direct_lookup"]
        )
    return None