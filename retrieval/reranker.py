"""
LexRAG - Re-Ranker (Sprint 3)
Cross-encoder re-ranking of retrieved results for higher precision.

Why re-ranking matters:
- Vector search retrieves by approximate neighborhood (fast but imprecise)
- BM25 retrieves by keyword overlap (fast but misses semantics)
- A cross-encoder reads BOTH query and document together → far more accurate
- But cross-encoders are slow, so we only run them on the top-K candidates

The two-stage pipeline:
  Stage 1 (Retrieval): Fast approximate search → top 20 candidates
  Stage 2 (Re-ranking): Accurate cross-encoder → top 5 final results

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- 22MB, runs on CPU
- Trained on MS MARCO passage ranking
- Freely available on HuggingFace

For testing without network: FakeReranker uses a deterministic scoring
function based on keyword overlap — no model download required.
"""

import re
from typing import Optional
from loguru import logger
from retrieval.merger import RetrievalResult


class Reranker:
    """
    Cross-encoder re-ranker using sentence-transformers.
    Lazy-loads model on first use.
    """

    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        self._model = None
        logger.info(f"Reranker initialized (model: {self.MODEL_NAME})")

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading cross-encoder model: {self.MODEL_NAME}...")
            self._model = CrossEncoder(self.MODEL_NAME)
            logger.info("Cross-encoder loaded.")
        return self._model

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 5
    ) -> list[RetrievalResult]:
        """
        Re-ranks results using cross-encoder scores.

        Cross-references (is_cross_reference=True) are not re-ranked —
        they are appended after the re-ranked primary results.

        Args:
            query: The user query string
            results: Merged results from RRF
            top_k: Final number of primary results to return

        Returns:
            Re-ranked results (primary) + cross-reference results appended
        """
        if not results:
            return results

        # Separate primary results from cross-references
        primary = [r for r in results if not r.is_cross_reference]
        cross_refs = [r for r in results if r.is_cross_reference]

        if not primary:
            return results

        model = self._load_model()

        # Build (query, document) pairs for cross-encoder
        pairs = [(query, r.document) for r in primary]

        logger.debug(f"Re-ranking {len(pairs)} candidates with cross-encoder...")
        scores = model.predict(pairs)

        # Assign re-rank scores
        for result, score in zip(primary, scores):
            result.rerank_score = float(score)

        # Sort by re-rank score descending
        primary.sort(key=lambda x: x.rerank_score, reverse=True)

        # Return top_k primary results + all cross-references
        final = primary[:top_k] + cross_refs
        logger.info(
            f"Re-ranking complete: {len(primary)} → top {min(top_k, len(primary))} "
            f"+ {len(cross_refs)} cross-refs"
        )
        return final


class FakeReranker:
    """
    Deterministic re-ranker for testing — no model download needed.
    Scores based on keyword overlap between query and document.
    Produces consistent results across runs.
    """

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 5
    ) -> list[RetrievalResult]:
        primary = [r for r in results if not r.is_cross_reference]
        cross_refs = [r for r in results if r.is_cross_reference]

        if not primary:
            return results

        # Score by word overlap
        query_words = set(re.findall(r'\w+', query.lower()))

        for result in primary:
            doc_words = set(re.findall(r'\w+', result.document.lower()))
            overlap = len(query_words & doc_words)
            # Also boost if query words appear in section title
            title_words = set(re.findall(r'\w+', result.section_title.lower()))
            title_overlap = len(query_words & title_words)
            result.rerank_score = float(overlap + title_overlap * 2)

        primary.sort(key=lambda x: x.rerank_score, reverse=True)
        return primary[:top_k] + cross_refs