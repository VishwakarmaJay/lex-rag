"""
LexRAG - Reciprocal Rank Fusion Merger (Sprint 3)
Combines results from semantic search and BM25 into a single ranked list.

Why RRF:
- Semantic search returns cosine similarity scores (0-1)
- BM25 returns term frequency scores (0-∞, not comparable)
- You cannot simply average them — the scales are totally different
- RRF converts both to rank-based scores that ARE comparable
- Formula: score = Σ 1 / (k + rank)  where k=60 (standard constant)

RRF is preferred over score normalization because:
- It is robust to outlier scores
- It does not assume any score distribution
- It has been empirically validated across many IR benchmarks
"""

from dataclasses import dataclass, field
from loguru import logger


# RRF constant — 60 is the standard value from the original paper
RRF_K = 60


@dataclass
class RetrievalResult:
    """
    A single unified retrieval result after merging and re-ranking.
    Carries everything needed for the IRAC generation layer.
    """
    chunk_id: str
    document: str                           # Full chunk text
    metadata: dict                          # All chunk metadata
    rrf_score: float = 0.0                  # Final merged score
    semantic_score: float = 0.0            # Original semantic similarity
    bm25_score: float = 0.0                # Original BM25 score
    rerank_score: float = 0.0             # Cross-encoder score (set later)
    sources: list[str] = field(default_factory=list)  # ["semantic", "bm25"]
    is_cross_reference: bool = False        # True if fetched via cross-ref expansion

    # Convenience accessors into metadata
    @property
    def section_num(self) -> str:
        return self.metadata.get("section_num", "")

    @property
    def section_title(self) -> str:
        return self.metadata.get("section_title", "")

    @property
    def act_short(self) -> str:
        return self.metadata.get("act_short", "")

    @property
    def act_name(self) -> str:
        return self.metadata.get("act_name", "")

    @property
    def chapter_num(self) -> str:
        return self.metadata.get("chapter_num", "")

    @property
    def cross_references(self) -> list[str]:
        refs = self.metadata.get("cross_references", "")
        return [r.strip() for r in refs.split(",") if r.strip()] if refs else []

    @property
    def has_exception(self) -> bool:
        return bool(self.metadata.get("has_exception", False))

    @property
    def has_proviso(self) -> bool:
        return bool(self.metadata.get("has_proviso", False))

    def get_citation(self) -> str:
        return (
            f"Section {self.section_num}, {self.act_name}, "
            f"Chapter {self.chapter_num}, Page {self.metadata.get('page_start', '?')}"
        )


def reciprocal_rank_fusion(
    semantic_results: list[dict],
    bm25_results: list[dict],
    k: int = RRF_K
) -> list[RetrievalResult]:
    """
    Merges two ranked result lists using Reciprocal Rank Fusion.

    Each result gets score = Σ 1/(k + rank) summed across all lists
    it appears in. Higher score = more relevant.

    Args:
        semantic_results: Results from vector store, sorted by score desc
        bm25_results: Results from BM25, sorted by score desc
        k: RRF constant (default 60)

    Returns:
        Merged list of RetrievalResult sorted by rrf_score descending
    """
    # Build a unified dict keyed by chunk_id
    merged: dict[str, RetrievalResult] = {}

    def _get_or_create(result_dict: dict) -> RetrievalResult:
        chunk_id = result_dict["chunk_id"]
        if chunk_id not in merged:
            merged[chunk_id] = RetrievalResult(
                chunk_id=chunk_id,
                document=result_dict.get("document", ""),
                metadata=result_dict.get("metadata", {}),
            )
        return merged[chunk_id]

    # Process semantic results
    for rank, result in enumerate(semantic_results):
        entry = _get_or_create(result)
        entry.rrf_score += 1.0 / (k + rank + 1)
        entry.semantic_score = result.get("score", 0.0)
        if "semantic" not in entry.sources:
            entry.sources.append("semantic")

    # Process BM25 results
    for rank, result in enumerate(bm25_results):
        entry = _get_or_create(result)
        entry.rrf_score += 1.0 / (k + rank + 1)
        entry.bm25_score = result.get("score", 0.0)
        if "bm25" not in entry.sources:
            entry.sources.append("bm25")

    # Sort by RRF score descending
    ranked = sorted(merged.values(), key=lambda x: x.rrf_score, reverse=True)

    logger.debug(
        f"RRF merge: {len(semantic_results)} semantic + "
        f"{len(bm25_results)} bm25 → {len(ranked)} unique results"
    )
    return ranked


def deduplicate_results(results: list[RetrievalResult]) -> list[RetrievalResult]:
    """
    Removes duplicate section numbers from results, keeping highest scored.
    Important for cross-reference expanded results where the same section
    may appear multiple times.
    """
    seen_sections: dict[str, RetrievalResult] = {}
    for result in results:
        key = f"{result.act_short}_{result.section_num}"
        if key not in seen_sections:
            seen_sections[key] = result
        else:
            # Keep the one with higher RRF score
            if result.rrf_score > seen_sections[key].rrf_score:
                seen_sections[key] = result

    deduped = sorted(seen_sections.values(), key=lambda x: x.rrf_score, reverse=True)
    return deduped