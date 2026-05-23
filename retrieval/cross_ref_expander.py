"""
LexRAG - Cross-Reference Expander (Sprint 3)
Automatically fetches sections referenced inside retrieved results.

Why this matters:
- Section 302 (murder) says "as defined in section 300"
- Without expansion, the user gets S.302 but not S.300 (definition of murder)
- The LLM then cannot explain what "murder" means — it's in S.300
- Cross-ref expansion pulls S.300 automatically alongside S.302

How it works:
1. For each retrieved section, read its cross_references metadata field
2. Look up those sections directly in the vector store by section ID
3. Add them to the result set tagged as is_cross_reference=True
4. Deduplicate — don't add if already in the primary results

This is "context expansion at retrieval time" — a key legal RAG technique.
"""

from loguru import logger
from retrieval.merger import RetrievalResult
from indexing.vector_store import VectorStore


def expand_cross_references(
    primary_results: list[RetrievalResult],
    vector_store: VectorStore,
    max_refs_per_result: int = 3,
    max_total_expansions: int = 5
) -> list[RetrievalResult]:
    """
    Fetches sections cross-referenced by primary results.

    Args:
        primary_results: Already retrieved and merged results
        vector_store: VectorStore to fetch cross-referenced sections from
        max_refs_per_result: Max cross-refs to expand per result
        max_total_expansions: Cap on total new sections added

    Returns:
        Original results + cross-referenced sections appended at end
        (cross-referenced sections have is_cross_reference=True)
    """
    if not primary_results:
        return primary_results

    # Build set of already-retrieved section IDs to avoid duplicates
    retrieved_ids = {r.chunk_id for r in primary_results}
    retrieved_section_keys = {
        f"{r.act_short}_{r.section_num}" for r in primary_results
    }

    expansions: list[RetrievalResult] = []
    expansion_count = 0

    for result in primary_results:
        if expansion_count >= max_total_expansions:
            break

        cross_refs = result.cross_references[:max_refs_per_result]
        if not cross_refs:
            continue

        act_short = result.act_short
        act_year = result.metadata.get("act_year", "")

        for ref_section_num in cross_refs:
            if expansion_count >= max_total_expansions:
                break

            # Skip if this section is already in our results
            ref_key = f"{act_short}_{ref_section_num}"
            if ref_key in retrieved_section_keys:
                continue

            # Build the chunk_id to look up
            # Format: {ACT_SHORT}_{ACT_YEAR}_{SECTION_NUM}_0
            ref_chunk_id = f"{act_short}_{act_year}_{ref_section_num}_0"

            # Try to fetch from vector store
            chunk = vector_store.get_chunk_by_id(ref_chunk_id, act_short, act_year)

            if chunk:
                expansion = RetrievalResult(
                    chunk_id=chunk["chunk_id"],
                    document=chunk["document"],
                    metadata=chunk["metadata"],
                    rrf_score=0.0,      # Cross-refs don't have a retrieval score
                    is_cross_reference=True,
                    sources=["cross_reference"]
                )
                expansions.append(expansion)
                retrieved_section_keys.add(ref_key)
                expansion_count += 1
                logger.debug(
                    f"Cross-ref expanded: {result.section_num} → {ref_section_num} "
                    f"({act_short})"
                )
            else:
                logger.debug(
                    f"Cross-ref not found: {act_short}_{act_year}_{ref_section_num}"
                )

    if expansions:
        logger.info(
            f"Cross-reference expansion: added {len(expansions)} sections "
            f"({', '.join(e.section_num for e in expansions)})"
        )

    return primary_results + expansions