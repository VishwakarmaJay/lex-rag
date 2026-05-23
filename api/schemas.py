"""
LexRAG API - Pydantic v2 request/response schemas.

Explicit schemas (rather than returning dataclass dicts) give a stable
OpenAPI contract and control over which fields are exposed. Mapping helpers
build these from the pipeline dataclasses.
"""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from reasoning.pipeline import QueryResult
from reasoning.irac_generator import IracResponse
from retrieval.merger import RetrievalResult
from indexing.pipeline import IndexingResult


# ── Requests ────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str = Field(..., min_length=1, description="Plain-language legal question")
    act_short: str | None = Field(None, description="Restrict to one act, e.g. 'IPC'")
    act_year: str | None = Field(None, description="Act year, e.g. '1860' (required if act_short given)")
    top_k: int = Field(5, ge=1, le=20, description="Number of sections to retrieve")
    llm_prefer: str = Field("auto", description="'auto' | 'groq' | 'ollama' | 'fake'")


# ── Response components ─────────────────────────────────────────────────────

class IracOut(BaseModel):
    model_config = ConfigDict(extra="ignore")

    issue: str = ""
    rule: str = ""
    application: str = ""
    conclusion: str = ""
    warning: str = ""
    citations: list[str] = []
    verified_sections: list[str] = []
    unverified_sections: list[str] = []
    confidence: Literal["high", "medium", "low"] = "low"
    confidence_reason: str = ""
    confidence_badge: str = ""
    disclaimer: str = ""

    @classmethod
    def from_dataclass(cls, irac: IracResponse) -> "IracOut":
        return cls(
            issue=irac.issue,
            rule=irac.rule,
            application=irac.application,
            conclusion=irac.conclusion,
            warning=irac.warning,
            citations=irac.citations,
            verified_sections=irac.verified_sections,
            unverified_sections=irac.unverified_sections,
            confidence=irac.confidence,
            confidence_reason=irac.confidence_reason,
            confidence_badge=irac.confidence_badge,
            disclaimer=irac.disclaimer,
        )


class RetrievalHitOut(BaseModel):
    model_config = ConfigDict(extra="ignore")

    section_num: str
    section_title: str
    act_short: str
    chapter_num: str
    rerank_score: float
    is_cross_reference: bool

    @classmethod
    def from_dataclass(cls, r: RetrievalResult) -> "RetrievalHitOut":
        return cls(
            section_num=r.section_num,
            section_title=r.section_title,
            act_short=r.act_short,
            chapter_num=r.chapter_num,
            rerank_score=r.rerank_score,
            is_cross_reference=r.is_cross_reference,
        )


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: str
    irac: IracOut
    hits: list[RetrievalHitOut]
    acts_searched: list[str]
    elapsed_seconds: float

    @classmethod
    def from_result(cls, result: QueryResult) -> "QueryResponse":
        return cls(
            query=result.query,
            irac=IracOut.from_dataclass(result.irac),
            hits=[RetrievalHitOut.from_dataclass(r) for r in result.retrieval.results],
            acts_searched=result.retrieval.acts_searched,
            elapsed_seconds=result.elapsed_seconds,
        )


class ActOut(BaseModel):
    model_config = ConfigDict(extra="ignore")

    collection_name: str
    chunk_count: int


class SectionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    section_num: str
    section_title: str
    act_short: str
    document: str
    citation: str


class UploadResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    act_name: str
    act_short: str
    act_year: str
    total_sections: int
    total_chunks: int
    collection_name: str
    status: str
    elapsed_seconds: float

    @classmethod
    def from_result(cls, result: IndexingResult) -> "UploadResponse":
        return cls(
            act_name=result.act_name,
            act_short=result.act_short,
            act_year=result.act_year,
            total_sections=result.total_sections,
            total_chunks=result.total_chunks,
            collection_name=result.collection_name,
            status=result.status,
            elapsed_seconds=result.elapsed_seconds,
        )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_loaded: bool
    llm_ready: bool
    indexed_acts: int


class DeleteResponse(BaseModel):
    deleted: bool
    act: str
