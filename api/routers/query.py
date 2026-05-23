"""LexRAG API - Core query endpoint (full IRAC pipeline)."""

from fastapi import APIRouter, HTTPException
from loguru import logger

from api.schemas import QueryRequest, QueryResponse
from reasoning.pipeline import run_query_safe

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    """
    Run the full pipeline: fact extraction -> hybrid retrieval -> IRAC
    generation -> hallucination guard. Returns grounded, citation-verified
    IRAC analysis.
    """
    if req.act_short and not req.act_year:
        raise HTTPException(status_code=422, detail="act_year is required when act_short is provided")

    result, error = run_query_safe(
        query=req.query,
        act_short=req.act_short,
        act_year=req.act_year,
        llm_prefer=req.llm_prefer,
    )

    if error or result is None:
        logger.error(f"Query failed: {error}")
        raise HTTPException(status_code=500, detail=f"Query pipeline error: {error}")

    return QueryResponse.from_result(result)
