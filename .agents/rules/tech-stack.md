---
trigger: always_on
---

# LexRAG — Tech Stack

> **Constraint:** ₹0 budget — 100% open source, runs fully local  
> **Philosophy:** Start simple, swap up when needed. Every tool chosen has a lightweight entry point and a production-grade upgrade path.  

---

## Stack at a Glance

| Layer | Tool (Primary) | Tool (Fallback) | Cost |
|---|---|---|---|
| PDF Parsing | PyMuPDF | pdfplumber | Free |
| Structure Detection | Custom regex parser | — | Free |
| Embeddings | sentence-transformers + LEGAL-BERT | Cohere free tier | Free |
| Vector DB | ChromaDB → Qdrant | — | Free |
| Keyword Search | rank_bm25 | Elasticsearch OSS | Free |
| LLM | Ollama + Llama 3 | Groq free tier | Free |
| Orchestration | LlamaIndex | LangChain | Free |
| Backend API | FastAPI | — | Free |
| UI (dev) | Streamlit | — | Free |
| UI (prod) | Next.js | — | Free |
| Hosting (dev) | Local / Docker | — | Free |
| Hosting (prod) | HuggingFace Spaces / Vercel | — | Free |

---

## Layer 1 — PDF Parsing

### PyMuPDF (fitz)
**Role:** Primary text extractor for all digital PDF files.  
**Why:** PyMuPDF is the fastest and most accurate Python library for extracting text from digitally-born PDFs. It preserves layout information, font sizes, and page structure — all of which are useful signals for detecting section boundaries in a law book. It exposes a clean Python API and processes even large documents (500+ pages) in under a second.  
**Install:** `pip install pymupdf`  
**Usage in LexRAG:** Extract raw text page by page, preserving page numbers for citation. Pass extracted text to the structure detector.

### pdfplumber
**Role:** Fallback for complex layouts, tables, and multi-column documents.  
**Why:** Some law books — particularly those with schedules, forms, or punishment tables — use layouts that confuse PyMuPDF. pdfplumber excels at extracting tabular content and handles column-based layouts better. It is slower than PyMuPDF so it is only invoked when the primary parser produces malformed output.  
**Install:** `pip install pdfplumber`  
**Usage in LexRAG:** Invoked automatically when the structure detector finds anomalous section patterns that suggest a parsing error.

### Custom Regex Structure Detector
**Role:** Convert raw extracted text into a structured hierarchy of chapters, sections, and sub-sections.  
**Why:** No off-the-shelf library understands legal document structure. Section numbering conventions differ across acts — IPC uses bare numbers (302), some acts use alphanumeric (66D), others use nested notation (Section 2(1)(b)). A hand-crafted regex parser with patterns tuned to Indian legal document conventions is more reliable than a generic document parser.  
**Key patterns:**
```python
CHAPTER_PATTERN    = r'CHAPTER\s+[IVXLCDM\d]+'
SECTION_PATTERN    = r'(Section|Sec\.?|S\.)\s*(\d+[A-Za-z]?)'
SUBSECTION_PATTERN = r'\((\d+)\)\s'
CLAUSE_PATTERN     = r'\(([a-z])\)\s'
CROSS_REF_PATTERN  = r'(Section|Sec\.?|S\.)\s*(\d+[A-Za-z]?)(?:\s*\((\d+)\))?'
```

---

## Layer 2 — Embeddings

### sentence-transformers
**Role:** Convert text chunks into dense vector representations for semantic search.  
**Why:** The `sentence-transformers` library provides a clean interface to dozens of open source embedding models that run fully locally with no API calls. Models range from tiny (all-MiniLM-L6-v2 at 22MB) to large (all-mpnet-base-v2 at 420MB). All run on CPU — GPU is not required.  
**Install:** `pip install sentence-transformers`  
**Recommended model for development:** `all-MiniLM-L6-v2` — fast, small, good enough to start.  
**Recommended model for production:** `LEGAL-BERT` — pre-trained on legal corpora.

### LEGAL-BERT
**Role:** Domain-specific embedding model for legal text.  
**Why:** General-purpose embedding models like all-MiniLM were trained on web text. Legal language has a very different distribution — terms like "grievous hurt", "mens rea", "actus reus", "cognizable offence", and "non-bailable warrant" have precise legal meanings that general models may not capture well. LEGAL-BERT was pre-trained on legal corpora including court decisions, legislation, and contracts. It produces embeddings where legally similar sections cluster together even when surface wording differs significantly.  
**Source:** Available on HuggingFace — `nlpaueb/legal-bert-base-uncased`  
**Install:** Downloaded automatically by `sentence-transformers` when specified by name.

### Cohere Embed v3 (free tier fallback)
**Role:** Cloud embedding option when local compute is insufficient.  
**Why:** Cohere's free tier provides 1000 embedding API calls per month with no credit card required. This is sufficient for embedding a single law book (typically 300-500 sections) with calls to spare for query-time embedding. Useful on machines with very limited RAM where even small local models are slow.  
**Note:** Using Cohere means section text leaves the local machine. Not recommended for sensitive documents.

---

## Layer 3 — Vector Database

### ChromaDB (development)
**Role:** Local vector store for development and testing.  
**Why:** ChromaDB requires zero infrastructure setup. It runs as a Python library — no Docker, no server, no configuration. Data is persisted to a local directory. It supports multiple collections (one per act) and basic metadata filtering. It is the fastest way to get a working vector store up and running.  
**Install:** `pip install chromadb`  
**Upgrade trigger:** Switch to Qdrant when the total number of chunks across all uploaded acts exceeds 50,000, or when query latency on ChromaDB exceeds 2 seconds.

### Qdrant (production)
**Role:** Production-grade vector database with per-collection isolation.  
**Why:** Qdrant is the best open source vector database available. It supports payload filtering (filter by act name, chapter, section number before vector search), multiple named collections (one isolated index per act), and efficient hybrid search combining dense and sparse vectors. It runs locally via Docker with a single command and has a clean REST and Python client API.  
**Install:** `docker pull qdrant/qdrant && docker run -p 6333:6333 qdrant/qdrant`  
**Python client:** `pip install qdrant-client`  
**Collection design:** One Qdrant collection per uploaded act. Collection name = sanitized act name (e.g., `ipc_1860`, `it_act_2000`). The query router iterates all collections at query time and merges results.

---

## Layer 4 — Keyword Search (BM25)

### rank_bm25
**Role:** Exact keyword search across all section text.  
**Why:** BM25 is essential for legal RAG because legal queries often contain exact terms that must be matched precisely — section numbers, defined legal terms, act names. A query like "Section 302" should deterministically retrieve Section 302, not whatever section is semantically nearest. BM25 guarantees this. `rank_bm25` is a pure Python implementation requiring no infrastructure.  
**Install:** `pip install rank-bm25`  
**Usage:** One BM25 index per act, built at upload time from section text. At query time, the expanded query terms hit all BM25 indexes. Results are merged with vector search results before re-ranking.

### Elasticsearch OSS (scale-up option)
**Role:** Distributed keyword search when BM25 index grows large.  
**Why:** `rank_bm25` loads the entire index into memory. For very large document collections (multiple acts, thousands of sections), memory usage becomes a problem. Elasticsearch OSS provides the same BM25 algorithm with disk-backed indexing, fast updates, and a powerful query DSL. The open source version is fully free.  
**Install:** Via Docker — `docker pull elasticsearch:8.11.0`

---

## Layer 5 — LLM

### Ollama + Llama 3 (primary)
**Role:** The core language model that generates IRAC output from retrieved chunks.  
**Why:** Ollama is the simplest way to run large language models locally. One install command, one pull command, and you have a fully functional LLM API running on localhost — compatible with the OpenAI API format. Llama 3 8B produces excellent structured output and follows constrained prompts reliably. The 8B model runs on any machine with 8GB RAM. The 70B model requires a GPU or 64GB RAM but produces significantly better legal reasoning.  
**Install:** Download from ollama.com — then `ollama pull llama3`  
**API:** Exposes `http://localhost:11434/api/generate` — drop-in for OpenAI API calls.

### Mistral 7B (lightweight alternative)
**Role:** Faster local LLM on memory-constrained machines.  
**Why:** Mistral 7B runs faster than Llama 3 8B with comparable reasoning quality. On machines with 8GB RAM where Llama 3 runs slowly, Mistral is a better choice for development iteration. Pull with `ollama pull mistral`.

### Groq API (free tier cloud fallback)
**Role:** High-speed cloud LLM when local inference is too slow for productive development.  
**Why:** Groq's free tier runs Llama 3 70B at extremely high token generation speed (hundreds of tokens per second) with no cost and no credit card required — only a rate limit. This is useful when developing on a slow machine and wanting fast iteration cycles. Note that query content leaves the local machine when using Groq.  
**Register:** console.groq.com — free API key, no card required.

---

## Layer 6 — Orchestration

### LlamaIndex (primary)
**Role:** Connects the entire pipeline — from document ingestion through chunking, embedding, indexing, retrieval, and generation.  
**Why:** LlamaIndex is purpose-built for RAG pipelines over structured documents. Its node parser system is more flexible than LangChain for custom chunking strategies — critical for section-level legal chunking. It has first-class support for metadata filtering, hybrid search, and re-ranking. Its document hierarchy model (Document → Node → Chunk) maps naturally to the legal hierarchy (Act → Chapter → Section → Sub-section).  
**Install:** `pip install llama-index`

### LangChain (alternative / complementary)
**Role:** Alternative orchestration, especially useful for multi-step agent workflows.  
**Why:** LangChain has a larger ecosystem of integrations and is more familiar to most developers. It is a reasonable choice if the team is already comfortable with it. LangChain and LlamaIndex can also be used together — LlamaIndex for document ingestion and retrieval, LangChain for agent orchestration and tool use.  
**Install:** `pip install langchain`

---


---

## Re-ranking, Backend & Frontend

**Re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (22MB, CPU, via sentence-transformers). Scores each (query, section) pair jointly — far more accurate than vector similarity alone. Run after merge, before LLM context building.

**FastAPI** — REST backend. Endpoints: `POST /upload`, `GET /acts`, `POST /query`, `GET /section/{id}`, `DELETE /acts/{name}`. Install: `pip install fastapi uvicorn`.

**Streamlit** — Development UI in pure Python. Zero frontend code. Deploy free to HuggingFace Spaces for public demos. Install: `pip install streamlit`.

**Next.js** — Production frontend. Free self-host, deploys to Vercel free tier.

**Infrastructure:** All services run locally via Docker during development. For free public hosting: HuggingFace Spaces (Streamlit UI), Vercel (Next.js), Oracle Cloud Always Free (backend — 4 OCPUs, 24GB RAM, no expiry).

---

## Dependency File

```txt
pymupdf==1.24.0
pdfplumber==0.11.0
sentence-transformers==3.0.0
rank-bm25==0.2.2
chromadb==0.5.0
qdrant-client==1.9.0
llama-index==0.10.0
fastapi==0.111.0
uvicorn==0.30.0
streamlit==1.35.0
transformers==4.41.0
torch==2.3.0
pydantic==2.7.0
```