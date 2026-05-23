"""LexRAG API - Health/readiness endpoint."""

from fastapi import APIRouter

from api import deps
from api.schemas import HealthResponse
from indexing.pipeline import list_indexed_acts

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Readiness check: model load state, LLM availability, indexed act count."""
    try:
        indexed = len(list_indexed_acts())
    except Exception:
        indexed = 0
    return HealthResponse(
        status="ok" if deps.readiness.models_loaded else "degraded",
        models_loaded=deps.readiness.models_loaded,
        llm_ready=deps.readiness.llm_ready,
        indexed_acts=indexed,
    )
