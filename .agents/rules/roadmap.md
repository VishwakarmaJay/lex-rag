---
trigger: always_on
---

# LexRAG — Project Roadmap

> **Vision:** Become the most trusted open source legal reasoning engine for Indian law — accessible to every citizen, student, and legal professional without cost or technical barriers.  
> **Horizon:** 12 months across 4 phases  
> **Cost:** ₹0 throughout all phases  

---

## Phase 1 — Core Engine (Weeks 1–8)

**Theme:** Build the foundation right. One domain, one language, one format — done perfectly.

**Target users:** Law students, legal researchers, developers evaluating the tool.

### What Gets Built

**PDF Ingestion Pipeline**
A robust parser that takes any digitally-born Indian law book PDF and produces a clean, structured JSON hierarchy of chapters, sections, sub-sections, and clauses — with cross-references detected and stored as metadata on every chunk. The parser handles the inconsistent section numbering conventions used across different Indian acts and correctly separates provisions, exceptions, illustrations, and explanations.

**Hybrid Retrieval System**
A three-path retrieval system combining semantic vector search (LEGAL-BERT embeddings in Qdrant), exact keyword search (BM25 via rank_bm25), and automatic cross-reference graph expansion. Results from all three paths are merged using Reciprocal Rank Fusion and re-ranked by a cross-encoder before being passed to the LLM. The system queries all uploaded act indexes simultaneously, enabling multi-act retrieval from a single query.

**Legal Reasoning Pipeline**
A query understanding layer that extracts structured fact patterns from plain language input, expands legal synonyms, classifies query intent, and generates targeted clarifying questions when the query is too vague. The fact pattern drives retrieval and populates the Application section of the IRAC output.

**IRAC Generation with Hallucination Guard**
An LLM generation layer using Ollama + Llama 3 with a constrained system prompt that produces structured IRAC output grounded strictly in retrieved text. A post-generation verification layer catches every hallucinated section number before the response reaches the user. Every output carries verified citations, a confidence score, and a mandatory disclaimer.

**FastAPI Backend + Streamlit UI**
A REST API exposing all pipeline functionality and a Streamlit UI for testing, demonstration, and initial user access. Deployed on HuggingFace Spaces for free public access.

### Phase 1 Success Metrics
- Top-3 retrieval accuracy above 85% on 100-query golden test set
- Zero hallucinated section numbers across all test queries
- End-to-end query response under 15 seconds on a standard laptop
- At least 2 acts indexed and queryable simultaneously (IPC + IT Act)
- Streamlit demo live on HuggingFace Spaces

### Phase 1 Exit Criteria
Phase 1 is complete when the golden test set evaluation passes all success metrics AND at least 10 external users (students or researchers) have used the system and provided feedback.

---

## Phase 2 — Expansion (Weeks 9–16)

**Theme:** More coverage, better quality, broader audience.

**Target users:** Law students, junior lawyers, legal educators, journalists.

### What Gets Built

**Expanded Act Coverage**
Ingest and index the full set of core Indian criminal and procedural acts:
- Indian Penal Code 1860 (or BNS 2023)
- Code of Criminal Procedure 1973 (or BNSS 2023)
- Information Technology Act 2000
- Prevention of Corruption Act 1988
- Protection of Children from Sexual Offences Act 2012
- Scheduled Castes and Scheduled Tribes (Prevention of Atrocities) Act 1989
- Narcotic Drugs and Psychotropic Substances Act 1985
- Motor Vehicles Act 1988

Each act is ingested through the existing pipeline with act-specific regex patterns tuned to that act's structural conventions. An act registry tracks all indexed acts with version information, last updated date, and amendment status.

**Civil Law Support**
Extend the pipeline to handle civil law queries — property disputes, contract law, family law, consumer protection. Civil law requires different query understanding patterns (plaintiff/defendant rather than accused/victim, remedy rather than punishment) and different IRAC output fields (relief sought, limitation period, burden of proof). A query classifier routes incoming queries to either the criminal or civil reasoning sub-pipeline.

**Judgement Integration**
Ingest landmark Supreme Court and High Court judgements as a supplementary knowledge base. Judgements are chunked differently from statutes — by holding, ratio decidendi, and obiter dicta rather than by section number. Relevant judgements are retrieved alongside statutory sections and presented in a separate "Case Law" block below the IRAC output. Source: Indian Kanoon open data export (freely available).

**LEGAL-BERT Upgrade**
Replace `all-MiniLM-L6-v2` with `LEGAL-BERT` (nlpaueb/legal-bert-base-uncased) for all embeddings. Re-embed all indexed acts. Measure retrieval quality improvement on the golden test set. Expected improvement: 5–10 percentage points on top-3 accuracy for complex legal queries where terminology differs significantly from plain language.

**Amendment Tracking**
Build a version management system that tracks multiple versions of the same act (IPC 1860 vs BNS 2023, CrPC 1973 vs BNSS 2023). Every section in the index carries a version tag. When a query retrieves a section, the system checks if a newer version of that section exists and presents both — highlighting what changed. This is critical in the current Indian legal landscape where many practitioners are working across the old and new codes simultaneously.

**Improved Query Understanding**
Replace the few-shot LLM-based fact extractor with a fine-tuned classification model trained on a dataset of 1000+ legal queries labelled by domain, intent, and fact type. This reduces latency (no LLM call needed for fact extraction) and improves accuracy on edge cases.

**Production UI**
Replace the Streamlit prototype with a Next.js frontend featuring a proper search interface, section browser, citation viewer, query history, and act management dashboard. Deploy on Vercel free tier.

### Phase 2 Success Metrics
- 8+ acts indexed and queryable
- Civil law query support with correct routing
- Top-3 accuracy above 90% on expanded golden test set (200 queries including civil law)
- Amendment version shown on every response
- Judgement retrieval returns relevant case law for 70% of criminal queries
- UI deployed on Vercel and accessible publicly

---

---

## Phase 3 — Intelligence (Weeks 17–24)

**Theme:** Move from retrieval-augmented generation to genuine legal reasoning.

**Target users:** Legal professionals, law firms, legal aid organizations.

### What Gets Built

**Fine-Tuned Legal LLM** — Fine-tune Mistral 7B on Indian legal IRAC analyses. Training data: law school exam answers, public domain legal commentaries, and synthetically generated IRAC analyses reviewed by law students. Platform: Google Colab T4 GPU free tier or Kaggle free notebooks. Zero cost.

**Element-of-Offence Checker** — Explicit element checker for the top 100 most queried offences. Each offence is modelled as a required set of elements. The system checks each element against the extracted fact pattern and reports: satisfied, uncertain, or not met. This mirrors how a lawyer actually reasons about a case.

**Sentence & Punishment Analyser** — For any set of applicable sections, compute: min/max sentence, whether imprisonment is mandatory, bailable vs non-bailable, cognizable vs non-cognizable, jurisdiction, and limitation period. Shown as a structured block below the IRAC output.

**Procedural Guidance Layer** — Automatically append procedural guidance to every criminal response: how to file an FIR, which police station has jurisdiction, arrest without warrant rules, investigation time limits, which court will try the offence. Sourced from CrPC / BNSS sections auto-retrieved by offence type.

**Query Memory & Context Threading** — Conversation-style querying where follow-up questions build on prior context. System correctly modifies the fact pattern and re-runs retrieval for follow-ups like "What if the victim is a senior citizen?"

### Phase 3 Success Metrics
- Fine-tuned model rated higher quality than base Llama 3 in blind review by law students
- Element checker correct on 90% of test cases
- Punishment analyser correct for all top-50 offences
- Context threading resolves follow-ups correctly 80% of the time

---

## Phase 4 — Platform (Weeks 25–48)

**Theme:** Scale to the ecosystem. Make LexRAG the infrastructure layer for Indian legal tech.

**Target users:** The Indian public, legal tech startups, courts, legal aid NGOs, law schools.

### What Gets Built

**Regional Language Support** — Query input in Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati via IndicTrans2 (open source, runs locally). IRAC output translated back to user language. Regional language act versions indexed as separate language-specific collections.

**Mobile Application** — React Native app (iOS + Android) via Expo free tier. Citizens describe a situation in their language and receive instant legal guidance. Free on Play Store.

**Public API Platform** — Open LexRAG as a public API with free tier and open source SDK. Legal tech developers build their own products on top. Rate limiting and versioning via Traefik (open source).

**Community Act Repository** — Community-maintained repository of pre-indexed acts on HuggingFace Hub. PR-based review ensures quality. Scales coverage to state-level acts and specialized legislation without a central team bottleneck.

**Offline Mode** — Single downloadable executable bundling Ollama, Qdrant, FastAPI, and UI with pre-indexed core acts. Targeted at legal aid workers in rural areas. Functional on a 4GB RAM Android tablet.

**LexRAG-Eval (open source benchmark)** — Release golden test set and evaluation harness as a standalone open source project. Legal tech developers benchmark their own RAG pipelines against LexRAG.

### Phase 4 Success Metrics
- 6 Indian languages supported for query input
- Android app live on Play Store, free
- Public API with 100+ registered developers
- 20+ acts in the community repository
- Offline package functional on a 4GB RAM device
- Adopted by at least 5 law schools

---

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Local LLM quality too low for legal reasoning | Medium | High | Fine-tune in Phase 3; use Groq free tier as bridge |
| PDF structure too inconsistent to parse | Medium | High | Act-specific parser variants; manual override for edge cases |
| Legal accuracy challenged | Medium | High | Mandatory disclaimers; law student review panel in Phase 2 |
| HuggingFace Spaces too slow for public use | Low | Medium | Self-host on Oracle Cloud Always Free (4 OCPUs, 24GB RAM) |
| BNS/BNSS version confusion | High | Medium | Explicit version tagging and parallel indexes from Phase 2 |

---

## Permanent Commitments

**Free forever.** LexRAG core is open source and free to use, deploy, and modify. No paid tier for core legal reasoning.

**No hallucination tolerance.** The hallucination guard ships in Phase 1 and is never removed. Every output carries verified citations or an explicit uncertainty flag.

**Always a tool, never a lawyer.** The mandatory disclaimer that LexRAG provides legal information — not legal advice — is non-removable by any configuration or user setting.

**Open evaluation.** The golden test set and all evaluation results are always publicly available for independent verification and community accountability.