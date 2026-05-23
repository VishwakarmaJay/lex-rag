"""
LexRAG - Indexing Pipeline (Sprint 2)
Orchestrates the full Sprint 2 pipeline:
  ParsedAct → Chunk → Embed → ChromaDB + BM25

Usage:
    from indexing.pipeline import index_act, search_act

    # Index an act
    result = index_act(parsed_act, act_short="IPC", act_year="1860")

    # Search it
    hits = search_act("punishment for murder", act_short="IPC", act_year="1860")
"""

import os
import time
from dataclasses import dataclass
from loguru import logger

from ingestion.models import ParsedAct
from indexing.chunker import Chunk, chunk_parsed_act
from indexing.embedder import Embedder
from indexing.vector_store import VectorStore
from indexing.bm25_store import BM25Store


# ── Singletons (shared across calls in same process) ─────────────────────────
_embedder: Embedder | None = None
_vector_store: VectorStore | None = None
_bm25_store: BM25Store | None = None


def default_embed_model() -> str:
    """Embedding model key from env (LEXRAG_EMBED_MODEL), default 'mini'."""
    return os.environ.get("LEXRAG_EMBED_MODEL", "mini")


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(model_key=default_embed_model())
    return _embedder


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def get_bm25_store() -> BM25Store:
    global _bm25_store
    if _bm25_store is None:
        _bm25_store = BM25Store()
    return _bm25_store


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class IndexingResult:
    """Summary of a completed indexing run."""
    act_short: str
    act_year: str
    act_name: str
    total_sections: int
    total_chunks: int
    collection_name: str
    bm25_index_path: str
    elapsed_seconds: float
    status: str = "success"
    error: str = ""

    def __str__(self):
        return (
            f"IndexingResult({self.act_short} {self.act_year}: "
            f"{self.total_sections} sections → {self.total_chunks} chunks, "
            f"{self.elapsed_seconds:.2f}s, status={self.status})"
        )


# ── Main pipeline ─────────────────────────────────────────────────────────────

def index_act(
    parsed_act: ParsedAct,
    model_key: str | None = None,
    force_reindex: bool = False
) -> IndexingResult:
    """
    Full Sprint 2 indexing pipeline for one act.

    Steps:
    1. Chunk sections (section-level with merge/split rules)
    2. Embed chunks (sentence-transformers, local)
    3. Upsert to ChromaDB collection
    4. Build and save BM25 index

    Args:
        parsed_act: Output from Sprint 1 ingest_pdf()
        model_key: Embedding model ('mini', 'mpnet', 'legal')
        force_reindex: Re-index even if collection already exists

    Returns:
        IndexingResult summary
    """
    start_time = time.time()
    if model_key is None:
        model_key = default_embed_model()
    act_short = parsed_act.metadata.act_short
    act_year = parsed_act.metadata.act_year
    act_name = parsed_act.metadata.act_name

    logger.info("=" * 60)
    logger.info(f"LexRAG Indexing Pipeline")
    logger.info(f"Act    : {act_name} ({act_short} {act_year})")
    logger.info(f"Model  : {model_key}")
    logger.info("=" * 60)

    vs = get_vector_store()
    bm25 = get_bm25_store()

    # ── Check if already indexed ──────────────────────────────────────────
    if not force_reindex and vs.collection_exists(act_short, act_year):
        logger.info(f"Collection for {act_short}_{act_year} already exists. "
                    f"Use force_reindex=True to re-index.")
        # Still return a valid result
        acts = vs.list_acts()
        collection_name = vs.collection_name_for(act_short, act_year)
        chunk_count = next(
            (a["chunk_count"] for a in acts if a["collection_name"] == collection_name),
            0
        )
        return IndexingResult(
            act_short=act_short,
            act_year=act_year,
            act_name=act_name,
            total_sections=len(parsed_act.sections),
            total_chunks=chunk_count,
            collection_name=collection_name,
            bm25_index_path=bm25._index_file(act_short, act_year),
            elapsed_seconds=0.0,
            status="already_indexed"
        )

    # ── Step 1: Chunk ─────────────────────────────────────────────────────
    logger.info("[1/4] Chunking sections...")
    chunks = chunk_parsed_act(parsed_act)
    logger.info(f"  {len(parsed_act.sections)} sections → {len(chunks)} chunks")

    # ── Step 2: Embed ─────────────────────────────────────────────────────
    logger.info("[2/4] Embedding chunks...")
    embedder = Embedder(model_key=model_key)
    embeddings = embedder.embed_chunks(chunks)
    logger.info(f"  Embedded {len(embeddings)} chunks (dim={len(embeddings[0]) if embeddings else 0})")

    # ── Step 3: Upsert to ChromaDB ────────────────────────────────────────
    logger.info("[3/4] Upserting to ChromaDB...")
    collection_name = vs.upsert_chunks(
        chunks=chunks,
        embeddings=embeddings,
        act_short=act_short,
        act_year=act_year
    )

    # ── Step 4: Build BM25 index ──────────────────────────────────────────
    logger.info("[4/4] Building BM25 index...")
    bm25.build_and_save(chunks, act_short, act_year)
    bm25_path = bm25._index_file(act_short, act_year)

    elapsed = time.time() - start_time
    result = IndexingResult(
        act_short=act_short,
        act_year=act_year,
        act_name=act_name,
        total_sections=len(parsed_act.sections),
        total_chunks=len(chunks),
        collection_name=collection_name,
        bm25_index_path=bm25_path,
        elapsed_seconds=elapsed
    )

    logger.info("=" * 60)
    logger.info(f"Indexing complete in {elapsed:.2f}s")
    logger.info(f"  Chunks   : {len(chunks)}")
    logger.info(f"  ChromaDB : {collection_name}")
    logger.info(f"  BM25     : {bm25_path}")
    logger.info("=" * 60)

    return result


def search_act(
    query: str,
    act_short: str,
    act_year: str,
    top_k: int = 5,
    search_type: str = "semantic"
) -> list[dict]:
    """
    Search a single act's index.

    Args:
        query: Plain language query
        act_short: e.g. "IPC"
        act_year: e.g. "1860"
        top_k: Number of results
        search_type: "semantic" | "bm25" | "both"

    Returns:
        List of result dicts sorted by score
    """
    results = []
    embedder = get_embedder()
    vs = get_vector_store()
    bm25 = get_bm25_store()

    if search_type in ("semantic", "both"):
        query_embedding = embedder.embed_query(query)
        semantic_results = vs.query(query_embedding, act_short, act_year, top_k)
        results.extend(semantic_results)

    if search_type in ("bm25", "both"):
        bm25_results = bm25.search(query, act_short, act_year, top_k)
        results.extend(bm25_results)

    # Sort by score
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def search_all_acts(
    query: str,
    top_k_per_act: int = 5,
    search_type: str = "semantic"
) -> list[dict]:
    """
    Search ALL indexed acts simultaneously.

    Args:
        query: Plain language query
        top_k_per_act: Results per act
        search_type: "semantic" | "bm25" | "both"

    Returns:
        Merged results from all acts, sorted by score
    """
    results = []
    embedder = get_embedder()
    vs = get_vector_store()
    bm25 = get_bm25_store()

    if search_type in ("semantic", "both"):
        query_embedding = embedder.embed_query(query)
        semantic_results = vs.query_all_acts(query_embedding, top_k_per_act)
        results.extend(semantic_results)

    if search_type in ("bm25", "both"):
        bm25_results = bm25.search_all_acts(query, top_k_per_act)
        results.extend(bm25_results)

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def list_indexed_acts() -> list[dict]:
    """Returns all currently indexed acts."""
    return get_vector_store().list_acts()


def delete_act_index(act_short: str, act_year: str) -> bool:
    """Removes an act from both ChromaDB and BM25 indexes."""
    vs = get_vector_store()
    bm25 = get_bm25_store()
    v_deleted = vs.delete_act(act_short, act_year)
    b_deleted = bm25.delete_index(act_short, act_year)
    return v_deleted or b_deleted
