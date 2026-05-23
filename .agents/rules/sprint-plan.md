---
trigger: always_on
---

# LexRAG — Sprint Plan

> **Methodology:** Agile sprints, 1 week each  
> **Total sprints:** 8  
> **Total duration:** 8 weeks  
> **Team size:** 1–2 developers  
> **Definition of Done:** Each sprint ends with a working, testable deliverable — not just code written.

---

## Sprint Overview

| Sprint | Name | Duration | Deliverable |
|---|---|---|---|
| S1 | Foundation & PDF Parser | Week 1 | Clean section-level text from any digital law PDF |
| S2 | Chunking & Indexing | Week 2 | Searchable vector index of a full act |
| S3 | Hybrid Retrieval | Week 3 | Working retrieval pipeline returning top-K sections |
| S4 | Query Understanding | Week 4 | Fact extraction and query expansion layer |
| S5 | LLM + IRAC Generation | Week 5 | End-to-end IRAC output from a single query |
| S6 | Hallucination Guard | Week 6 | Verified, citation-backed output with zero hallucinated sections |
| S7 | Multi-Act & API | Week 7 | Multi-act cross-querying + FastAPI backend |
| S8 | UI + Evaluation | Week 8 | Streamlit UI + golden test set evaluation |

---

## Sprint 1 — Foundation & PDF Parser

**Goal:** Given any digital law book PDF, produce a clean, structured JSON output with every chapter, section, sub-section, and clause correctly identified and separated.

**Why this first:** Everything downstream — chunking, embedding, retrieval, generation — depends on having clean, correctly structured input. A bad parser poisons the entire pipeline. This must be solved completely before anything else is built.

### Tasks

**Task 1.1 — Project setup**
- Create Git repository with branch strategy (main, dev, feature/*)
- Set up Python virtual environment and `requirements.txt`
- Create project folder structure:
  ```
  lexrag/
  ├── ingestion/       # PDF parsing and chunking
  ├── indexing/        # Embedding and vector DB
  ├── retrieval/       # Search and re-ranking
  ├── reasoning/       # Query understanding and LLM generation
  ├── api/             # FastAPI backend
  ├── ui/              # Streamlit frontend
  ├── tests/           # Test suite
  └── data/            # Sample law PDFs for testing
  ```
- Install and verify: PyMuPDF, pdfplumber, pytest

**Task 1.2 — PDF classifier**
- Write a function that takes a PDF path and classifies it as digital-born or scanned
- For digital-born: confirm text is extractable via PyMuPDF
- Return metadata: page count, estimated section count, file size, encoding

**Task 1.3 — Primary text extractor**
- Implement `extract_text_pymupdf(pdf_path)` — returns list of `{page_num, raw_text}` objects
- Strip page numbers, running headers, and footers using pattern detection
- Preserve text flow across page breaks (handle sections split across pages)
- Handle edge cases: blank pages, pages with only images, footnote text

**Task 1.4 — Structure detector (regex parser)**
- Implement hierarchical pattern matching for:
  - Chapter headings (CHAPTER I, CHAPTER XVI, etc.)
  - Section declarations (Section 302, Sec. 66D, S. 420, etc.)
  - Sub-section markers — (1), (2), (3)
  - Clause markers — (a), (b), (c)
  - Cross-references within text — "as defined in Section 2(b)"
- Output: nested JSON structure of the act

**Task 1.5 — Output schema design**
- Define the `LegalSection` data model:
  ```python
  class LegalSection:
      section_id: str         # "IPC_302"
      act_name: str           # "Indian Penal Code 1860"
      chapter_num: str        # "XVI"
      chapter_title: str      # "Of Offences Affecting the Human Body"
      section_num: str        # "302"
      section_title: str      # "Punishment for murder"
      full_text: str          # Complete section text
      sub_sections: list      # List of sub-section texts
      cross_references: list  # ["300", "303"]
      page_start: int         # Page number in source PDF
      page_end: int           # Page number in source PDF
  ```

**Task 1.6 — Tests**
- Unit tests for each regex pattern against known section formats
- Integration test: parse IPC PDF, verify count of sections matches known count (511 sections in IPC)
- Edge case tests: sections with provisos, explanation clauses, illustrations

### Sprint 1 Definition of Done
- Parser correctly identifies all 511 sections of the IPC from a test PDF with less than 5 misidentifications
- Output JSON is valid and matches the `LegalSection` schema for every section
- All tests pass
- Code is committed and reviewed

---

## Sprint 2 — Chunking & Indexing

**Goal:** Take the structured output from Sprint 1 and build a searchable vector index in ChromaDB with correct metadata on every chunk.

### Tasks

**Task 2.1 — Chunking strategy implementation**
- Implement section-level chunker: one chunk per section (primary strategy)
- Implement sub-section chunker: one chunk per sub-section for long sections (>500 tokens)
- Define chunking rules:
  - If section text < 50 tokens: merge with adjacent sub-section to avoid orphan chunks
  - If section text > 500 tokens: split at sub-section boundaries, not character count
  - Always keep section number and title in every chunk (prepend to text)
- Add metadata to every chunk: act_name, chapter, section_num, section_title, cross_references, page_start, token_count

**Task 2.2 — Embedding pipeline**
- Install and configure `sentence-transformers`
- Load `all-MiniLM-L6-v2` as the development embedding model
- Implement `embed_chunks(chunks)` — returns list of `{chunk, embedding, metadata}`
- Benchmark embedding speed: target under 60 seconds for full IPC (511 sections)

**Task 2.3 — ChromaDB setup and ingestion**
- Set up ChromaDB with local persistence directory
- Create one collection per act: collection name = `{act_name}_{year}` (e.g., `ipc_1860`)
- Implement `ingest_act(sections, act_name)` — embeds all chunks and upserts to collection
- Verify: query ChromaDB directly and confirm metadata is stored correctly

**Task 2.4 — BM25 index**
- Build `rank_bm25` index from section text for the same act
- Persist BM25 index to disk using pickle
- Implement `build_bm25_index(sections, act_name)` and `load_bm25_index(act_name)`

**Task 2.5 — Ingestion pipeline integration**
- Wire together: PDF → parser → chunker → embedder → ChromaDB + BM25
- Implement as a single `ingest_pdf(pdf_path, act_name)` function
- Add progress logging at each stage

**Task 2.6 — Tests**
- Verify chunk count matches expected section count
- Verify metadata completeness on a random sample of 20 chunks
- Verify BM25 index retrieves Section 302 when queried with "302"

### Sprint 2 Definition of Done
- Full IPC ingested into ChromaDB and BM25 in under 5 minutes on a standard laptop
- Every chunk has complete metadata
- Direct index query returns correct sections

---

---

## Sprint 3 — Hybrid Retrieval

**Goal:** Given a query, return top-K relevant sections using semantic + keyword search with cross-reference expansion.

**Key tasks:**
- Semantic search via ChromaDB. Keyword search via rank_bm25. Merge with Reciprocal Rank Fusion.
- Cross-reference expander: auto-fetch sections referenced in retrieved results.
- Re-ranker: cross-encoder `ms-marco-MiniLM-L-6-v2` scores (query, section) pairs, returns top-K.
- Multi-act router: run retrieval against all indexed collections, merge and tag by source act.
- Tests: "murder" returns S.300 and S.302 in top 3. "online fraud" returns IPC 420 + IT Act 66D.

**Definition of Done:** Correct primary section in top 3 for 15/20 test queries. Multi-act results tagged correctly. Latency under 3 seconds on CPU.

---

## Sprint 4 — Query Understanding

**Goal:** Transform plain language queries into structured fact patterns that improve retrieval accuracy.

**Key tasks:**
- Intent classifier: offence_query / punishment_query / definition_query / procedure_query / rights_query.
- Fact extractor: LLM extracts act_type, intent, parties, victim, aggravating factors as structured JSON.
- Legal synonym expander: plain words → legal terms dictionary (beat up → assault, grievous hurt; steal → theft, robbery, dacoity).
- Clarification dialog: when confidence is low, generate targeted questions (Was force used? Was it from a person or property?).
- Tests: fact extraction on 10 queries. Synonym expansion improves recall on 3 ambiguous queries.

**Definition of Done:** Valid structured output for all test queries. Expansion demonstrably improves retrieval on ambiguous inputs.

---

## Sprint 5 — LLM + IRAC Generation

**Goal:** End-to-end IRAC output from a single user query using Ollama + Llama 3.

**Key tasks:**
- Ollama + Llama 3 8B setup. Verify local API. Implement LLM wrapper.
- IRAC system prompt: cite only retrieved sections, state elements of offence, include what must be proved, end with disclaimer.
- Context builder: format retrieved chunks for prompt, cap at 3000 tokens.
- Wire full pipeline: query → fact extract → retrieve → rerank → context → LLM → IRAC.
- 10 test queries, manual quality review.

**Definition of Done:** Pipeline runs for all queries. IRAC output grounded and coherent for 8/10. All cited section numbers match retrieved set.

---

## Sprint 6 — Hallucination Guard

**Goal:** Catch and remove hallucinated section numbers before output reaches the user.

**Key tasks:**
- Regex extractor for all section number formats. Cross-check against retrieved set.
- Tag verified sections with citations. Flag or remove unverified sections.
- Confidence scoring: High / Medium / Low. Citation format: [Section 302, IPC 1860, Chapter XVI, Page 187].
- Test: inject hallucinated section, verify caught. 20 queries, zero false passes.

**Definition of Done:** Zero hallucinations across 20 queries. Every output has confidence score and formatted citations.

---

## Sprint 7 — Multi-Act & FastAPI Backend

**Goal:** Multiple acts queryable simultaneously via REST API.

**Key tasks:**
- Qdrant migration (Docker). One collection per act. Ingest IT Act alongside IPC.
- FastAPI endpoints: upload, list, query, get section, delete. Async LLM calls. OpenAPI docs.
- Verify cross-act query: online fraud returns IPC 420 + IT Act 66D.

**Definition of Done:** 2+ acts indexed. All endpoints working. Results tagged by source act.

---

## Sprint 8 — UI + Evaluation

**Goal:** Streamlit UI + 100-query golden test set evaluation.

**Key tasks:**
- Streamlit: upload, query, IRAC display, citations, confidence, act selector, disclaimer.
- 100 golden queries (manually verified). Metrics: top-1, top-3, hallucination rate, latency.
- Deploy HuggingFace Spaces. README. Demo video.

**Definition of Done:** Top-3 accuracy above 85%. Zero hallucinations. UI live publicly.