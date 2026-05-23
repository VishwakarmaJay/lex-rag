"""
LexRAG - Reasoning Pipeline (Sprint 4)
End-to-end pipeline: query → facts → retrieve → generate IRAC

This is the main entry point for the full LexRAG pipeline.
It wires together all sprints:
  Sprint 1+2: Ingestion + Indexing (setup time)
  Sprint 3:   Hybrid Retrieval
  Sprint 4:   Fact Extraction + IRAC Generation

Usage:
    from reasoning.pipeline import run_query

    response = run_query(
        query="Someone beat me up with an iron rod on the street",
        act_short="IPC",
        act_year="1860",
        llm_prefer="fake"   # or "ollama" or "groq"
    )
    print(response.confidence_badge)
    print(response.issue)
    print(response.conclusion)
"""

import time
from dataclasses import dataclass
from loguru import logger

from reasoning.fact_extractor import extract_facts, FactPattern, QueryIntent
from reasoning.llm_client import get_llm_client, BaseLLMClient
from reasoning.irac_generator import generate_irac, IracResponse
from retrieval.pipeline import retrieve, RetrievalPipelineResult


@dataclass
class QueryResult:
    """
    Complete result of one end-to-end query.
    Contains everything for the UI to render.
    """
    query: str
    fact_pattern: FactPattern
    retrieval: RetrievalPipelineResult
    irac: IracResponse
    elapsed_seconds: float

    def is_successful(self) -> bool:
        return bool(self.irac.issue or self.irac.conclusion)


def run_query(
    query: str,
    act_short: str | None = None,
    act_year: str | None = None,
    top_k: int = 5,
    llm_prefer: str = "auto",
    llm_client: BaseLLMClient | None = None,
) -> QueryResult:
    """
    Full end-to-end LexRAG pipeline.

    Steps:
    1. Extract facts from plain language query
    2. Retrieve relevant sections (hybrid search + RRF + rerank)
    3. Generate IRAC analysis with hallucination guard

    Args:
        query:       Plain language user query
        act_short:   Search specific act e.g. "IPC" (None = all acts)
        act_year:    Act year e.g. "1860"
        top_k:       Number of sections to retrieve
        llm_prefer:  "auto" | "ollama" | "groq" | "fake"
        llm_client:  Provide your own client (overrides llm_prefer)

    Returns:
        QueryResult with facts, retrieval results, and IRAC analysis
    """
    start = time.time()

    logger.info("=" * 60)
    logger.info(f"LexRAG Query Pipeline")
    logger.info(f"Query : {query[:80]}{'...' if len(query) > 80 else ''}")
    logger.info("=" * 60)

    # ── Step 1: Extract facts ─────────────────────────────────────────────
    logger.info("[1/3] Extracting facts...")
    fact_pattern = extract_facts(query)
    logger.info(
        f"  act_type={fact_pattern.act_type.value}, "
        f"intent={fact_pattern.intent.value}, "
        f"confidence={fact_pattern.confidence:.2f}"
    )

    # ── Step 2: Retrieve sections ─────────────────────────────────────────
    logger.info("[2/3] Retrieving sections...")
    retrieval_result = retrieve(
        query=query,
        act_short=act_short,
        act_year=act_year,
        top_k=top_k,
        expand_refs=True,
        use_reranker=True,
    )
    logger.info(
        f"  Retrieved {len(retrieval_result.results)} sections "
        f"(top: {retrieval_result.top_sections(3)})"
    )

    # ── Step 3: Generate IRAC ─────────────────────────────────────────────
    logger.info("[3/3] Generating IRAC analysis...")

    # Get LLM client
    if llm_client is None:
        llm_client = get_llm_client(prefer=llm_prefer)

    irac = generate_irac(
        query=query,
        fact_pattern=fact_pattern,
        results=retrieval_result.results,
        llm_client=llm_client,
    )

    elapsed = time.time() - start

    logger.info("=" * 60)
    logger.info(f"Pipeline complete in {elapsed:.2f}s")
    logger.info(f"  Confidence : {irac.confidence}")
    logger.info(f"  Verified   : {irac.verified_sections}")
    logger.info(f"  Unverified : {irac.unverified_sections}")
    logger.info("=" * 60)

    return QueryResult(
        query=query,
        fact_pattern=fact_pattern,
        retrieval=retrieval_result,
        irac=irac,
        elapsed_seconds=elapsed
    )


def run_query_safe(
    query: str,
    act_short: str | None = None,
    act_year: str | None = None,
    top_k: int = 5,
    llm_prefer: str = "fake",
) -> tuple[QueryResult | None, str]:
    """
    Safe wrapper — catches all exceptions.
    Returns (result, error_message) — error is "" on success.
    """
    try:
        result = run_query(query, act_short, act_year, top_k=top_k, llm_prefer=llm_prefer)
        return result, ""
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        return None, str(e)