---
trigger: always_on
---

# LexRAG — Legal Fact-to-Law Reasoning Engine

> **Version:** 1.1 — Digital PDF  
> **Status:** In Design  
> **Cost:** ₹0 — 100% Open Source  
> **Language:** Python  

---

## 1. Overview

LexRAG is an intelligent legal research system that maps real-world fact patterns to applicable laws, sections, and legal reasoning. It is not a legal search engine — it is a **legal reasoning engine**.

Where a traditional search tool finds documents that contain similar words, LexRAG thinks like an experienced lawyer. It extracts structured facts from a user's plain language description, maps those facts to legal elements, retrieves the most relevant sections across one or more uploaded acts, verifies applicability, and produces a structured legal analysis — grounded entirely in the source text, with zero hallucinated section numbers.

The core insight driving LexRAG is this: a user's query is a **fact pattern**, and the law is a **set of conditions**. The system's job is to match facts to conditions — not just find similar text.

---

## 2. The Problem We Are Solving

Legal information in India is publicly available but practically inaccessible. The Indian Penal Code, the IT Act, the CrPC, and dozens of other acts are published as PDFs — but searching them is painful, interpreting them requires expertise, and understanding how multiple acts interact on a single incident is beyond the reach of most citizens, students, and even junior legal professionals.

Existing tools fall into two failure modes:

- **Keyword search tools** are too rigid. Searching "theft" returns every document that contains the word, with no understanding of context, intent, or legal elements.
- **General-purpose LLMs** are too loose. They produce fluent, confident answers that cite sections that do not exist, apply the wrong act, or miss critical exceptions and provisos.

LexRAG is built to solve both problems simultaneously — using RAG to ground answers in real legal text, and using a structured reasoning pipeline to ensure every answer is legally coherent.

---

## 3. Who Is This For

**Primary users:**

- Law students studying sections and their applicability
- Legal aid workers helping clients understand their rights
- Journalists and researchers working on legal topics
- Citizens trying to understand what law applies to their situation

**Secondary users:**

- Junior lawyers doing preliminary research
- Legal educators building curriculum around case studies
- Developers building legal tech products on top of LexRAG's API

---

## 4. Core Philosophy

LexRAG is built on four non-negotiable principles that were arrived at by combining the perspective of a 20-year experienced lawyer and a 20-year experienced software engineer:

**Principle 1 — Zero hallucination on section numbers**  
Every section number cited in any output must exist in the retrieved chunks from the uploaded document. If a section number cannot be verified, it is flagged — never presented as fact. This is the single most important rule in the system, because wrong legal advice causes real harm.

**Principle 2 — Always show the source**  
Every answer must link back to the exact section text, with the act name, chapter, and page reference. The user must be able to verify every claim independently.

**Principle 3 — Exceptions must always surface**  
If a section has a proviso, exception, or limitation that could apply to the user's facts, it must be shown — never hidden. Cases are often won or lost on exceptions that a junior researcher missed.

**Principle 4 — Version transparency**  
Every answer must declare which version of the law it is based on. This is critical in India right now where the IPC has been replaced by the BNS, and many practitioners are working across both versions simultaneously.

---

## 5. The IRAC Output Framework

Every response produced by LexRAG follows the IRAC framework — the standard structure used by lawyers worldwide to reason about legal problems.

**I — Issue**  
What is the precise legal question raised by the user's facts? This is extracted automatically from the fact pattern and stated clearly before any legal analysis begins.

**R — Rule**  
Which sections of law apply? Each section is shown with its full text pulled directly from the uploaded document, along with the act name, chapter, and section number.

**A — Application**  
How does each law apply to these specific facts — element by element? This is the most important part of the output. It does not just say "Section 302 applies." It explains which element of the offence is satisfied by which fact. For example: "The use of an iron rod satisfies the 'dangerous weapon' requirement under Section 326 because the section defines dangerous weapons to include any instrument capable of causing grievous hurt."

**C — Conclusion**  
What is the likely legal outcome? This includes the punishment range, what the prosecution must prove, and any concurrent sections that also apply. It ends with a mandatory disclaimer that this is AI-assisted analysis and not a substitute for professional legal advice.

---

## 6. System Architecture — Six Layers

### Layer 1 — Fact Extraction
The user describes a situation in plain language. The system parses this description into a structured fact object containing: the type of act (physical harm, financial fraud, cyber, property), intent markers (voluntary, accidental, negligent, fraudulent), the parties involved (individual, company, government), victim type (person, property, state), and any aggravating factors (weapon used, minor victim, repeat offence, public servant involved).

### Layer 2 — Legal Element Mapping
The structured fact object is mapped to legal elements. Each legal offence has a defined set of elements that must all be satisfied for the section to apply. The system checks which elements are satisfied by the extracted facts and which are uncertain or missing — and uses this to guide retrieval and to populate the Application section of the IRAC output.

### Layer 3 — Hybrid Retrieval
Retrieval runs through three parallel paths that are merged and re-ranked before being passed to the LLM. The first path is semantic search using vector embeddings — finding sections that are conceptually similar to the query. The second path is keyword search using BM25 — finding sections that contain exact legal terms like specific section numbers, defined legal words, or act names. The third path is graph traversal — when a retrieved section contains a cross-reference to another section, that referenced section is automatically fetched and included. All three paths run against all uploaded act indexes simultaneously, enabling multi-act cross-querying.

### Layer 4 — Applicability Check
Before passing retrieved chunks to the LLM, the system checks each candidate section: Are all elements of the offence satisfied by the extracted facts? Does any exception or proviso apply? Is there a more specific section that should override this general one? Are there concurrent sections from other acts that also apply? Only sections that pass this check proceed to generation.

### Layer 5 — IRAC Generation
The LLM receives the verified chunks and a constrained system prompt that instructs it to produce output strictly in IRAC format, to cite only sections present in the provided context, and to explicitly state what the prosecution must prove. The prompt forbids the model from inventing section numbers, inferring content not present in the retrieved text, or producing conclusions without grounding.

### Layer 6 — Hallucination Guard
After generation, a post-processing layer scans the output for every section number mentioned. Each number is cross-checked against the set of sections that were actually retrieved and passed to the LLM. Any section number in the output that was not in the retrieved set is flagged and either removed or marked as unverified before the response reaches the user.

---

## 7. Multi-Act Cross Querying

One of the most powerful features of LexRAG is its ability to query across multiple uploaded acts simultaneously. A single incident — for example, online financial fraud — can attract sections from the IPC (Section 420 — cheating), the IT Act (Section 66D — cheating by impersonation using computer), and possibly the CrPC for procedural questions.

Each uploaded act is stored in its own isolated vector index with act-level metadata. At query time, a shared query router hits all indexes simultaneously and merges the results. Results are tagged by source act and re-ranked together by a combined score that accounts for semantic similarity, keyword match, section authority, and amendment recency. The merged, re-ranked set is what gets passed to the LLM — giving it a unified view across all applicable laws.

---

## 8. V1 Scope

**In scope for version 1:**
- Digital born PDF files only (no scanned documents, no OCR)
- English language documents only
- Criminal law queries (offences, punishments, procedure)
- IRAC structured output format
- Source citation with every answer
- Multi-act cross querying across all uploaded PDFs
- Hallucination guard on all section numbers
- Version declaration on every response
- Mandatory disclaimer on every response

**Out of scope for version 1:**
- Scanned PDF processing and OCR pipeline
- Regional language support (Hindi, Marathi, Tamil, etc.)
- Case law and judgement retrieval
- Civil law and family law queries
- Amendment tracking UI and version diff view
- User authentication and saved query history
- Mobile application

---

## 9. Success Criteria

LexRAG version 1 will be considered successful when:

1. It can parse any standard digital law book PDF and correctly identify all chapter and section boundaries with greater than 95% accuracy.
2. It retrieves the correct primary section for a given fact pattern in the top 3 results at least 85% of the time, measured against a golden test set of 100 manually verified question-answer pairs.
3. It produces zero hallucinated section numbers in 100 consecutive test queries — meaning every section number in every output exists in the uploaded document.
4. It correctly surfaces applicable sections from a second act in multi-act queries at least 80% of the time for scenarios that are known to involve multiple acts.
5. End-to-end query response time from user input to IRAC output is under 15 seconds on a standard developer laptop with no GPU.

---

## 10. What This Is Not

LexRAG is a legal research assistance tool. It is not a lawyer. It does not provide legal advice. Every response it produces carries a mandatory disclaimer to this effect. The system is designed to help users understand what the law says and how it might apply — not to tell them what to do. Users are always encouraged to consult a qualified legal professional for decisions that affect their rights or obligations.