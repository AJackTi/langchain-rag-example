> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

# LangChain v1.x RAG Example (`langchain-rag-example`)

> **Project #1 / 9 in the hands-on RAG Mastery Series (one standalone repo per framework):**
> Master **Core RAG** from first principles with modern **LangChain v1.x** (LCEL — no legacy deprecated chains like `RetrievalQA`). Runs lightweight on a personal laptop (Apple Silicon 16 GB RAM, zero Docker required).

```text
data/docs/*.md
   │
   ▼  [1. Path-safe Loader + Metadata]        src/langchain_rag/ingest.py
   ▼  [2. MarkdownHeader + Recursive Split]   src/langchain_rag/ingest.py
   ├──────────────────────────┬──────────────────────────┐
   ▼                          ▼                          │
Chroma Vector Store      BM25 JSON Corpus                │
(.chroma/, cosine)       (.chroma/bm25_corpus.json)      │
   │                          │                          │
   └──────────┬───────────────┘                          │
              ▼  [3. Hybrid Search: Dense + BM25 + RRF]  src/langchain_rag/retrieval.py
              ▼  [4. Metadata Filter & min_vector_score]
              ▼  [5. LCEL Grounded Prompt + Citations]   src/langchain_rag/rag_chain.py
              ▼  [6. Hit@K & MRR Evaluation]             src/langchain_rag/eval.py
```

---

## 1. Six Core RAG Concepts You Will Master

| # | RAG Concept | Why It Matters | Where in Code |
|---:|---|---|---|
| 1 | **Ingestion & Metadata** | Attaching `source`, `category`, `section_path`, and `chunk_id` enables targeted filtering and source traceability. Enforces path-traversal and symlink-escape guards on document loading. | `src/langchain_rag/ingest.py` |
| 2 | **Structure-aware vs Naive Chunking** | Fixed-size character slicing breaks headings and context; two-stage splitting (`MarkdownHeaderTextSplitter` → `RecursiveCharacterTextSplitter`) preserves section semantics. | `split_documents_structured()` vs `split_documents_naive()` |
| 3 | **Dense Vector Search (Chroma)** | Retrieves by semantic similarity (cosine distance), handling paraphrased queries effectively. | `HybridRetriever._retrieve_vector()` |
| 4 | **BM25 + Hybrid Search (RRF)** | Pure dense search often misses exact identifiers (`ERR-4021`, `SVC-AUTH-02`, `SLA-99.95`). Fusing **Dense + BM25** via **Reciprocal Rank Fusion** (`1 / (60 + rank)`) delivers robust recall. | `tokenize()`, `reciprocal_rank_fusion()` |
| 5 | **Grounded Prompting, Citations & Refusal** | Constrains the LLM to answer strictly from context with `[chunk_id]` citations, and **refuses** any answer that has no valid citation or cites a `chunk_id` that was never retrieved. When retrieval returns no chunks it refuses without calling the LLM (hybrid/vector always return the nearest chunks unless you set `min_vector_score`). | `src/langchain_rag/rag_chain.py` |
| 6 | **Retrieval Evaluation (`Hit@K`, `MRR`)** | Measure RAG quantitatively instead of guessing — benchmark `vector` vs `bm25` vs `hybrid` against a curated evaluation set (`data/eval_questions.json`). | `src/langchain_rag/eval.py` |

---

## 2. Quick Start (3 Steps)

Requires **Python 3.11+** (verified on Python 3.13 / macOS Apple Silicon).

```bash
# 1. Create an isolated virtual environment and install the package
make setup

# 2. Create local configuration (never commit .env to Git)
cp .env.example .env

# 3. Run the full offline demo immediately (defaults to RAG_PROVIDER=fake; no API key or Ollama needed)
make demo
```

---

## 3. Switching LLM & Embedding Providers in `.env`

Configure `RAG_PROVIDER` in `.env` to choose between 3 modes:

### A. `RAG_PROVIDER=fake` *(default — instant offline demo & CI)*
* Zero API keys, minimal RAM/CPU, no model downloads.
* **Important:** `fake` uses deterministic token-hashing embeddings and a keyword-based stub strictly to inspect pipeline structure (chunking, BM25, RRF, citations) and run unit tests. Switch to `ollama` or `openai` to experience true semantic retrieval on paraphrased `eval` queries.

### B. `RAG_PROVIDER=ollama` *(100% free local inference on 16 GB Apple Silicon)*
1. Start Ollama and pull two lightweight models (~2.3 GB total):
   ```bash
   ollama serve
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```
2. Update `.env`:
   ```dotenv
   RAG_PROVIDER=ollama
   RAG_CHAT_MODEL=qwen2.5:3b
   RAG_EMBED_MODEL=nomic-embed-text
   OLLAMA_BASE_URL=http://127.0.0.1:11434
   ```
3. Re-run `make ingest` (always re-ingest after changing embedding models because vector dimensions change), then run `make eval` and `ask`.

### C. `RAG_PROVIDER=openai` *(lightest RAM ~250 MB — supports OpenAI)*
Update your private `.env` (never commit real keys):
```dotenv
RAG_PROVIDER=openai
OPENAI_API_KEY=your-real-api-key
RAG_CHAT_MODEL=gpt-4o-mini
RAG_EMBED_MODEL=text-embedding-3-small
```
Then re-run `make ingest`.

OpenAI itself is the only hosted API this mode was written against; no live endpoint is exercised by the test suite. Other OpenAI-compatible endpoints (Gemini, OpenRouter, ...) can be set through `OPENAI_BASE_URL` but are **untested**: embeddings are then sent as plain text rather than OpenAI token IDs, and the endpoint must serve both chat and embeddings. For a chat-only endpoint such as Groq, point embeddings elsewhere with `RAG_EMBED_BASE_URL` and `RAG_EMBED_API_KEY` (also untested live; the separate key is required so your chat key is never sent to another host).

---

## 4. Five Hands-on Labs

### Lab 1: Compare Naive Chunking vs Structure-aware Chunking
```bash
.venv/bin/python -m langchain_rag inspect-chunks --file data/docs/incident_runbook.md --chunk-size 350 --chunk-overlap 50
```
Observe how naive chunking cuts across headings and drops `section_path`, while structure-aware chunking retains the full hierarchical header trail.

### Lab 2: Ingest Documents & Verify Idempotency
```bash
.venv/bin/python -m langchain_rag ingest
```
Re-run after editing/adding/deleting files in `data/docs/`: both the Chroma collection and `.chroma/bm25_corpus.json` synchronize cleanly without duplicate stale chunks. The new index is built beside the old one and then swapped in, so a failed ingest leaves the old index usable.

### Lab 3: Compare `vector` vs `bm25` vs `hybrid` + Metadata Filtering
```bash
# Exact error code lookup
.venv/bin/python -m langchain_rag retrieve "ERR-4021" --mode vector --k 3
.venv/bin/python -m langchain_rag retrieve "ERR-4021" --mode bm25 --k 3
.venv/bin/python -m langchain_rag retrieve "ERR-4021" --mode hybrid --k 3

# Metadata category filter (architecture | runbook | policy | faq)
.venv/bin/python -m langchain_rag retrieve "VAT invoice" --mode hybrid --category policy --k 3

# Apply a cosine similarity floor before RRF
.venv/bin/python -m langchain_rag retrieve "Mars datacenter" --mode vector --min-vector-score 0.5 --k 3
```

### Lab 4: Grounded Q&A with `[chunk_id]` Citations & Refusal
```bash
# In-scope question -> grounded answer with [incident_runbook#...] citations
.venv/bin/python -m langchain_rag ask "What causes ERR-4021 and how do we fix it?" --mode hybrid --k 3

# Out-of-scope question -> refuses cleanly instead of hallucinating
.venv/bin/python -m langchain_rag ask "Does VelaCloud operate a datacenter on Mars?" --mode hybrid --k 3
```

The `Reason` line says why an answer was refused: `no_evidence`, `model_declined`, `no_valid_citation` or `unknown_citation`. Small models that forget to cite are refused. This only checks that each `chunk_id` is real, not that the chunk proves the claim (see Self-RAG in repo #2).

### Lab 5: Benchmark Retrieval Quality with `Hit@K` and `MRR`
```bash
.venv/bin/python -m langchain_rag eval --k 3
```
Run `eval` with `ollama` (`nomic-embed-text`) or `openai` (`text-embedding-3-small`), then adjust `--chunk-size` and `--chunk-overlap` during `ingest` to observe measurable shifts in `Hit@K` and `MRR`.

---

## 5. Testing & Security Practices

Run the full automated test suite (100% offline, no API key or Ollama required):
```bash
make test
```

Built-in security practices:
* **No secrets in source control:** `.env` is gitignored; `.env.example` contains placeholders only.
* **No `pickle` deserialization:** the BM25 index is persisted as UTF-8 JSON (`.chroma/bm25_corpus.json`) with atomic file replacement.
* **Path-traversal & symlink-escape guards:** every document path is verified via `Path.resolve().is_relative_to(base_dir.resolve())`.
* **Untrusted context:** retrieved text goes in a `<context>` block in the human message, not in the system prompt. This reduces prompt-injection risk; it does not remove it.
* **Hash-locked dependencies:** `make setup` installs from `requirements.lock`; run `make lock` (needs `uv`) after changing dependencies.
* **Pure CLI:** opens no network ports or external listeners.

---

## 6. Official References & Next Project

* **Official LangChain RAG deep-dive course:** [langchain-ai/rag-from-scratch](https://github.com/langchain-ai/rag-from-scratch) *(Query Translation, Routing, Multi-Representation Indexing, RAPTOR, CRAG, Self-RAG)*
* **Official LangChain Python Docs:** [LangChain RAG Tutorial](https://docs.langchain.com/oss/python/langchain/rag)
* **Next in series (#2/9):** [langgraph-rag-example](https://github.com/AJackTi/langgraph-rag-example) — upgrading from Core RAG to **Agentic RAG, Corrective RAG (CRAG) & Self-RAG**.

## License

[MIT](LICENSE)
