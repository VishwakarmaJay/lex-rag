"""
LexRAG API - FastAPI application.

Wraps the existing (Sprints 1-6) pipeline as a REST API. Heavy models
(mpnet embedder + cross-encoder reranker) are pre-warmed once at startup via
the lifespan so per-request latency stays ~3s instead of paying the ~15s cold
load on the first query.

Run: uvicorn api.main:app
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()  # ensure env config is present before pipeline imports read it

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from api import deps
from api.routers import health, query, acts


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm models and stores once at startup; record readiness for /health."""
    logger.info("LexRAG API starting — pre-warming models...")

    # Retrieval path singletons (used by every /query). Note: the getters only
    # instantiate the wrappers — the heavy weights load lazily on first use, so
    # we force that load here (embed a token, load the cross-encoder) to keep the
    # first real request fast (~3s) instead of ~15s.
    try:
        import retrieval.pipeline as rp
        rp.get_embedder().embed_query("warmup")          # load sentence-transformer
        rp.get_vector_store()
        rp.get_bm25_store()
        reranker = rp.get_reranker()
        if hasattr(reranker, "_load_model"):
            reranker._load_model()                       # load cross-encoder weights
        # Indexing path singletons (used by /acts/upload)
        import indexing.pipeline as ip
        ip.get_embedder()
        ip.get_vector_store()
        deps.readiness.models_loaded = True
        logger.info("Models + stores warmed.")
    except Exception as e:
        deps.readiness.errors.append(f"model warmup: {e}")
        logger.error(f"Model warmup failed: {e}")

    # LLM client — non-fatal if unavailable (e.g. no key / Ollama down)
    try:
        from reasoning.llm_client import get_llm_client
        get_llm_client(prefer=os.environ.get("LLM_PREFER", "auto"))
        deps.readiness.llm_ready = True
        logger.info("LLM client ready.")
    except Exception as e:
        deps.readiness.errors.append(f"llm: {e}")
        logger.warning(f"LLM not ready at startup: {e}")

    yield
    logger.info("LexRAG API shutting down.")


app = FastAPI(
    title="LexRAG API",
    description="Legal reasoning RAG engine for Indian law (IRAC output, citation-verified).",
    version="0.7.0",
    lifespan=lifespan,
)

# CORS — allow the React dev server (and configurable extra origins) to call the API.
_default_origins = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173"
_origins = os.environ.get("LEXRAG_CORS_ORIGINS", _default_origins).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(query.router)
app.include_router(acts.router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all: log the traceback, return a generic 500 (never leak internals)."""
    logger.exception(f"Unhandled error on {request.method} {request.url.path}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
