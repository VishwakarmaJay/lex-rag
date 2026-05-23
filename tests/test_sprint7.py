"""
LexRAG - Sprint 7 Test Suite
Tests for the FastAPI backend (api/).

All tests run fully offline: fake embedder + FakeReranker + fake LLM are
injected into the pipeline singletons BEFORE the TestClient lifespan runs, and
storage paths point at a tmp dir. No models download, no real DB is touched.

Run with:
    pytest tests/test_sprint7.py -v --tb=short
"""

import fitz
import pytest
from fastapi.testclient import TestClient

from indexing.vector_store import VectorStore
from indexing.bm25_store import BM25Store
from indexing.chunker import chunk_parsed_act
from ingestion.models import ParsedAct, ActMetadata
from retrieval.reranker import FakeReranker

# Reuse existing offline test helpers
from tests.test_sprint4 import make_fake_embedder, make_section


def _build_ipc_act() -> ParsedAct:
    # Each section text is kept well above the chunker's 30-token merge
    # threshold so every section becomes its own "<id>_0" chunk and is
    # retrievable by direct section lookup.
    sections = [
        make_section("300", "Murder",
            "Culpable homicide is murder if the act by which the death is caused is done "
            "with the intention of causing death, or if it is done with the intention of "
            "causing such bodily injury as the offender knows to be likely to cause the "
            "death of the person to whom the harm is caused, subject to the exceptions.",
            keywords=["murder", "culpable homicide"]),
        make_section("302", "Punishment for murder",
            "Whoever commits murder shall be punished with death, or imprisonment for life, "
            "and shall also be liable to fine. The court must record the reasons for the "
            "sentence awarded, and the prosecution must establish every ingredient of the "
            "offence beyond reasonable doubt before any conviction can be sustained.",
            cross_refs=["300"], keywords=["murder", "punishment", "imprisonment"]),
        make_section("326", "Voluntarily causing grievous hurt by dangerous weapons",
            "Whoever, except in the case provided for by section 335, voluntarily causes "
            "grievous hurt by means of any instrument for shooting, stabbing or cutting, or "
            "any instrument which, used as a weapon of offence, is likely to cause death, "
            "shall be punished with imprisonment for life, or imprisonment up to ten years.",
            keywords=["grievous hurt", "dangerous weapon", "voluntarily"]),
    ]
    return ParsedAct(
        metadata=ActMetadata(
            act_name="Indian Penal Code 1860", act_short="IPC", act_year="1860",
            total_sections=len(sections), total_chapters=1,
            source_pdf="ipc.pdf", total_pages=10, pdf_type="digital",
        ),
        sections=sections,
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient with all heavy components faked and storage in a tmp dir."""
    chroma_path = str(tmp_path / "chroma")
    bm25_path = str(tmp_path / "bm25")

    # Safe, offline env — set BEFORE importing api.main so its load_dotenv
    # (override=False) cannot clobber these with the real .env values.
    monkeypatch.setenv("LEXRAG_CHROMA_PATH", chroma_path)
    monkeypatch.setenv("LEXRAG_BM25_PATH", bm25_path)
    monkeypatch.setenv("LEXRAG_EMBED_MODEL", "mini")
    monkeypatch.setenv("LEXRAG_RERANKER", "fake")
    monkeypatch.setenv("LLM_PREFER", "fake")

    # Index a small IPC act into tmp stores with a fake embedder
    vs = VectorStore(db_path=chroma_path)
    bm25 = BM25Store(index_path=bm25_path)
    fake_emb = make_fake_embedder()
    parsed = _build_ipc_act()
    chunks = chunk_parsed_act(parsed)
    vs.upsert_chunks(chunks, fake_emb.embed_chunks(chunks), "IPC", "1860")
    bm25.build_and_save(chunks, "IPC", "1860")

    # Wire BOTH pipeline singleton sets to the same tmp stores + fakes
    import retrieval.pipeline as rp
    import indexing.pipeline as ip
    rp._embedder = fake_emb
    rp._vector_store = vs
    rp._bm25_store = bm25
    rp._reranker = FakeReranker()
    ip._embedder = fake_emb
    ip._vector_store = vs
    ip._bm25_store = bm25
    # index_act constructs Embedder() directly — patch it to the fake (upload path)
    monkeypatch.setattr(ip, "Embedder", lambda **kwargs: fake_emb)

    from api.main import app
    with TestClient(app) as c:
        yield c


# ── Health ──────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["models_loaded"] is True
        assert body["indexed_acts"] >= 1


# ── Query ───────────────────────────────────────────────────────────────────

class TestQuery:
    def test_query_returns_irac(self, client):
        r = client.post("/query", json={"query": "punishment for murder", "llm_prefer": "fake"})
        assert r.status_code == 200
        body = r.json()
        assert body["irac"]["disclaimer"]
        assert body["irac"]["conclusion"]
        assert "elapsed_seconds" in body

    def test_query_zero_hallucinations(self, client):
        r = client.post("/query", json={"query": "punishment for murder", "llm_prefer": "fake"})
        assert r.status_code == 200
        assert r.json()["irac"]["unverified_sections"] == []

    def test_query_hits_populated(self, client):
        r = client.post("/query", json={"query": "murder", "llm_prefer": "fake"})
        assert r.status_code == 200
        assert len(r.json()["hits"]) >= 1

    def test_query_empty_string_rejected(self, client):
        r = client.post("/query", json={"query": "", "llm_prefer": "fake"})
        assert r.status_code == 422

    def test_query_act_short_requires_year(self, client):
        r = client.post("/query", json={"query": "murder", "act_short": "IPC", "llm_prefer": "fake"})
        assert r.status_code == 422


# ── Acts: list + section lookup ─────────────────────────────────────────────

class TestActs:
    def test_list_acts(self, client):
        r = client.get("/acts")
        assert r.status_code == 200
        names = [a["collection_name"] for a in r.json()]
        assert "ipc_1860" in names

    def test_get_section_found(self, client):
        r = client.get("/acts/IPC_1860/sections/302")
        assert r.status_code == 200
        body = r.json()
        assert body["section_num"] == "302"
        assert "citation" in body

    def test_get_section_lowercase_act_key(self, client):
        r = client.get("/acts/ipc_1860/sections/302")
        assert r.status_code == 200
        assert r.json()["section_num"] == "302"

    def test_get_section_not_found(self, client):
        r = client.get("/acts/IPC_1860/sections/9999")
        assert r.status_code == 404

    def test_bad_act_key(self, client):
        r = client.get("/acts/IPC/sections/302")
        assert r.status_code == 422


# ── Acts: delete ────────────────────────────────────────────────────────────

class TestDelete:
    def test_delete_existing_act(self, client):
        r = client.delete("/acts/IPC_1860")
        assert r.status_code == 200
        assert r.json()["deleted"] is True

    def test_delete_missing_act(self, client):
        r = client.delete("/acts/ZZZ_9999")
        assert r.status_code == 404


# ── Acts: upload ────────────────────────────────────────────────────────────

class TestUpload:
    def _make_pdf(self, path):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            "Section 1. Short title.\n"
            "This Act may be called the Test Upload Act 2099.\n\n"
            "Section 2. Scope of Act.\n"
            "This Act extends to the whole of the test jurisdiction and applies broadly.",
        )
        doc.save(path)

    def test_upload_pdf(self, client, tmp_path):
        pdf_path = str(tmp_path / "test_act.pdf")
        self._make_pdf(pdf_path)
        with open(pdf_path, "rb") as f:
            r = client.post(
                "/acts/upload",
                files={"file": ("test_act.pdf", f, "application/pdf")},
                data={"act_name": "Test Upload Act 2099", "act_short": "TUA", "act_year": "2099"},
            )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["total_sections"] >= 1
        assert body["collection_name"] == "tua_2099"

        # The new act should now appear in the listing
        names = [a["collection_name"] for a in client.get("/acts").json()]
        assert "tua_2099" in names

    def test_upload_rejects_non_pdf(self, client, tmp_path):
        txt = str(tmp_path / "notes.txt")
        with open(txt, "w") as f:
            f.write("not a pdf")
        with open(txt, "rb") as f:
            r = client.post(
                "/acts/upload",
                files={"file": ("notes.txt", f, "text/plain")},
                data={"act_name": "X", "act_short": "X", "act_year": "2000"},
            )
        assert r.status_code == 415
