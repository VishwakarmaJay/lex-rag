---
title: LexRAG
emoji: ⚖️
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: 1.57.0
app_file: app.py
pinned: false
license: mit
---

# LexRAG — Indian law in plain words

A free, open, **trustworthy** legal-reasoning engine for Indian law. Describe a
situation in plain language and LexRAG retrieves the relevant statute sections
and explains them in IRAC form (Issue · Rule · Application · Conclusion) — with
**verified citations** and a hallucination guard, so it never invents a section
number.

> ⚖️ LexRAG provides AI-assisted legal **information, not legal advice**. Always
> consult a qualified advocate before acting.

## What it does
- **Plain-language first:** ask "someone beat me up with an iron rod" → get the gist, then the full analysis.
- **Hybrid retrieval:** semantic (mpnet) + BM25 + cross-reference expansion, re-ranked by a cross-encoder.
- **Citation-verified IRAC:** every cited section is checked against what was actually retrieved; unverified ones are flagged, never presented as fact.
- **Multi-act:** searches all indexed acts at once (currently IPC 1860 + IT Act 2000).

## Run locally
```bash
pip install -r requirements.txt
# one-time: build the index from the PDFs in data/
python ingest_acts.py
# launch the UI
streamlit run app.py
# or the REST API
uvicorn api.main:app
```
Set `GROQ_API_KEY` (free at console.groq.com) and `LLM_PREFER=groq` in `.env`
for the reasoning model. Ollama (`LLM_PREFER=ollama`) works locally too.

## Deploying to HuggingFace Spaces
1. Create a **Streamlit** Space; this repo's `app.py` is the entrypoint (declared above).
2. Commit the prebuilt index (`data/chroma_db/`, `data/bm25_indexes/`) so the Space ships ready-to-query.
3. Add `GROQ_API_KEY` as a Space **secret**. `LLM_PREFER` defaults to `groq` on Spaces (no Ollama there).
4. First load warms the models (~15s) once; subsequent queries are ~3s.

## Evaluation
```bash
python -m evaluation.run_eval --llm-prefer groq
```
Reports top-1 / top-3 retrieval accuracy, hallucination rate, and latency
(mean + p95), writing JSON to `evaluation/results/`. The bundled
`evaluation/golden_set.json` is a **~26-query starter set** — each `expected_sections`
entry should be verified against the act text, and the set grown toward 100
before quoting headline accuracy numbers.

## Project layout
```
ingestion/   PDF → structured sections        indexing/   chunk · embed · ChromaDB + BM25
retrieval/   hybrid search · rerank           reasoning/  fact extract · IRAC · hallucination guard
api/         FastAPI backend                  ui/         Streamlit "Nyaya" front end
evaluation/  golden set + metrics harness     data/       source PDFs + indexes
```

Built across 8 sprints; 257 passing tests. Free forever, no hallucination tolerance, always a tool — never a lawyer.
