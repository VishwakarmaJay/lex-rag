"""LexRAG API - Act management: list, section lookup, upload, delete."""

import os
import tempfile

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from loguru import logger

from api import deps
from api.schemas import ActOut, SectionResponse, UploadResponse, DeleteResponse
from indexing.pipeline import list_indexed_acts, delete_act_index, index_act
from ingestion.pipeline import ingest_pdf_safe
from retrieval.pipeline import retrieve_by_section

router = APIRouter(tags=["acts"])


def _parse_act_key(act: str) -> tuple[str, str]:
    """'IPC_1860' / 'ipc_1860' -> ('IPC', '1860'). Short code upper-cased to
    match the original-case chunk IDs stored at ingestion time."""
    if "_" not in act:
        raise HTTPException(status_code=422, detail="act must be '<SHORT>_<YEAR>', e.g. 'IPC_1860'")
    short, year = act.rsplit("_", 1)
    return short.upper(), year


def _reset_retrieval_singletons() -> None:
    """Force the query-path stores to rebuild so they see index mutations.
    Retrieval and indexing hold separate store instances."""
    import retrieval.pipeline as rp
    rp._vector_store = None
    rp._bm25_store = None


@router.get("/acts", response_model=list[ActOut])
def list_acts() -> list[ActOut]:
    """List all indexed acts and their chunk counts."""
    return [ActOut(**a) for a in list_indexed_acts()]


@router.get("/acts/{act}/sections/{num}", response_model=SectionResponse)
def get_section(act: str, num: str) -> SectionResponse:
    """Direct, deterministic lookup of a single section by number."""
    act_short, act_year = _parse_act_key(act)
    hit = retrieve_by_section(num, act_short, act_year)
    if hit is None:
        raise HTTPException(status_code=404, detail=f"Section {num} not found in {act}")
    return SectionResponse(
        section_num=hit.section_num,
        section_title=hit.section_title,
        act_short=hit.act_short,
        document=hit.document,
        citation=hit.get_citation(),
    )


@router.post("/acts/upload", response_model=UploadResponse)
async def upload_act(
    file: UploadFile = File(...),
    act_name: str = Form(...),
    act_short: str = Form(...),
    act_year: str = Form(...),
    force_fallback_extractor: bool = Form(False),
) -> UploadResponse:
    """Upload a digital law-book PDF, parse it, and index it (synchronous, ~30s)."""
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf") and file.content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=deps.upload_dir(), suffix=".pdf", delete=False
        ) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        parsed, error = ingest_pdf_safe(tmp_path, act_name, act_short, act_year)
        if error or parsed is None:
            logger.error(f"Ingestion failed for {filename}: {error}")
            status = 422 if ("Unsupported" in error or "Parsing failed" in error) else 500
            raise HTTPException(status_code=status, detail=error)

        result = index_act(parsed, force_reindex=True)
        _reset_retrieval_singletons()
        return UploadResponse.from_result(result)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.delete("/acts/{act}", response_model=DeleteResponse)
def delete_act(act: str) -> DeleteResponse:
    """Remove an act from both the vector and BM25 indexes."""
    act_short, act_year = _parse_act_key(act)
    deleted = delete_act_index(act_short, act_year)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Act {act} not found")
    _reset_retrieval_singletons()
    return DeleteResponse(deleted=True, act=act)
