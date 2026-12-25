# Design Document: `langchain-rag-example` (Project #1 of 8)

- **Date:** 2026-12-25
- **Target Local Path:** `/Users/ajackti/Downloads/Code/RAG/langchain-rag-example`
- **Target GitHub Repo:** `https://github.com/AJackTi/langchain-rag-example` (default: public; user may override to private)
- **Project Sequence Context:** Project #1 of 8 strictly separate RAG learning repos (`LangChain` → `LangGraph` → `Flowise` → `AnythingLLM` → `Pathway` → `PrivateGPT` → `Dify`; `RAGFlow` already exists in `/Users/ajackti/Downloads/Code/Go/ragflow-example` + fork `AJackTi/ragflow`).

---

## 1. Intent & Why

The user wants to deeply learn and master Retrieval-Augmented Generation (RAG) hands-on across 8 major libraries/platforms, keeping **each library in its own completely independent repository** (no monorepo/merged repo) and publishing each to GitHub under `AJackTi`.

**Project #1 (`langchain-rag-example`)** starts with the simplest, lightest, and most foundational library in the list so the user can build strong intuition for core RAG mechanics before moving to Agentic RAG (LangGraph), visual/Docker platforms (Flowise, AnythingLLM, Dify), streaming RAG (Pathway), and local-first server RAG (PrivateGPT).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Teach core RAG fundamentals hands-on** with modern **LangChain v1.x** (Python 3.13, no deprecated `RetrievalQA` chains):
   - Document loading & rich metadata attachment
   - Structure-aware chunking (`MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`) with side-by-side inspection against naive fixed-size chunking
   - Dense vector indexing & persistence via local **Chroma**
   - Lexical search (**BM25**) + **Hybrid Search (Dense + BM25 via Reciprocal Rank Fusion)** + metadata filtering
   - Grounded answer generation with inline citations (`[chunk_id]`) and explicit refusal when retrieved context lacks evidence
   - Quantitative mini-evaluation (`Hit@K` and `MRR`) comparing `vector` vs `bm25` vs `hybrid`
2. **Work cleanly on Apple M1 Pro (16 GB RAM)** with low resource footprint (~200–400 MB RAM in API/offline mode; ~3–5 GB when paired with small Ollama models).
3. **Zero-friction local runnability:** support 3 switchable provider backends via `.env`:
   - `ollama` — free local execution (`qwen2.5:3b` + `nomic-embed-text`, configurable)
   - `openai` — OpenAI or any OpenAI-compatible API (`OPENAI_BASE_URL` for Gemini/OpenRouter/Groq)
   - `fake` — deterministic offline embeddings & grounded extractor LLM so every CLI command and test runs immediately without API keys or running Ollama
4. **Clear Vietnamese documentation (`README.md`)** explaining every RAG concept demonstrated, step-by-step commands, and links to official LangChain learning resources (`langchain-ai/rag-from-scratch` and official LangChain RAG tutorials).
5. **Independent Git repository** cleanly committed and pushed to `https://github.com/AJackTi/langchain-rag-example`.

### Non-Goals
- No web frontend, REST server, authentication, or Docker stack in Project #1 (keep it a focused, minimal Python CLI).
- No Agentic RAG loops (query rewriting, CRAG, Self-RAG) — those belong to Project #2 (`langgraph-rag-example`).
- No PDF OCR / complex table parsing — those belong to RAGFlow / Docling workflows.
- No merging with any of the other 7 libraries or modifying the existing `ragflow-example` workspace.

### Anti-Goals
- **Toy "10-line naive vector RAG" that teaches bad habits:** skipping chunking inspection, metadata, hybrid search, citations, or evaluation would fail the user's learning goal.
- **Hidden magic / outdated LangChain 0.1 patterns:** using deprecated chains (`RetrievalQA`, `ConversationalRetrievalChain`) or obscure wrappers that hide how retrieval and prompting actually work.
- **Unsafe serialization or secret leaks:** using `pickle` for BM25 persistence or committing API keys.

---

## 3. Constraints

- **Hardware:** macOS Apple Silicon (M1 Pro, 10 cores, 16 GB unified RAM, ~96 GB free disk).
- **Toolchain available:** Python 3.13.5 (`pip 25.1`, no `uv` installed — use standard `python3 -m venv .venv`), `git`, `gh` (authenticated as `AJackTi`).
- **Credentials:** No LLM API keys are currently exported in the shell; Ollama is installed (`0.40.25`) but daemon is stopped.
- **Isolation:** Must live in its own standalone directory (`/Users/ajackti/Downloads/Code/RAG/langchain-rag-example`) and own GitHub repo (`AJackTi/langchain-rag-example`), completely independent of `/Users/ajackti/Downloads/Code/Go/ragflow-example`.
- **Security hygiene:**
  - Secrets read exclusively from environment / `.env` (gitignored); `.env.example` contains placeholders only.
  - Document ingestion validates resolved paths stay within the configured base documents directory (`Path.resolve()` + `is_relative_to`) to prevent path traversal.
  - Index/corpus persistence uses safe JSON (no `pickle` deserialization) and local Chroma directory (`.chroma/`, gitignored).

---

## 4. Approaches Considered

1. **Approach 1 (Selected by user): Standalone lean example repository per library on `AJackTi`**
   - *Design:* Create `/Users/ajackti/Downloads/Code/RAG/<lib>-rag-example` and push to `AJackTi/<lib>-rag-example`. Each repo contains clean, runnable code/config focused on that library's core RAG strength, automated offline tests, Vietnamese learning README, and links to upstream official examples.
   - *Trade-offs:* Low disk/RAM overhead, fast to study line-by-line, clean GitHub portfolio; does not mirror full upstream source trees.
   - *Why chosen:* Best match for the user's explicit requirements (separate repo per lib, simple first, low RAM/CPU, deep mastery of RAG).
2. **Approach 2 (Rejected): Fork each full upstream repo / official example repo onto `AJackTi`**
   - *Trade-offs:* Keeps full upstream history and notebooks, but bloats disk/GitHub with massive non-RAG codebases and slows down focused learning.
3. **Approach 3 (Rejected): Hybrid (custom repos for 4 code libs + upstream forks for 4 Docker platforms)**
   - *Trade-offs:* Inconsistent structure across the 8 repos; user explicitly selected Approach 1.

---

## 5. Architecture & Decided Design (`langchain-rag-example`)

### 5.1 Learning Dataset (`data/`)
A compact, realistic bilingual (Vietnamese + English technical terms/codes) corpus of 4 Markdown documents under `data/docs/` (e.g., internal engineering & product handbook for a fictional SaaS platform **VelaCloud**):
- `architecture.md` (`category: architecture`) — system specs, exact service codes (`SVC-AUTH-02`, `SLA-99.95`), latency SLOs, rate limits
- `incident_runbook.md` (`category: runbook`) — exact error codes (`ERR-4021`, `ERR-5088`), troubleshooting steps, escalation matrix
- `billing_policy.md` (`category: policy`) — pricing tiers, refund window, invoice rules
- `onboarding_faq.md` (`category: faq`) — onboarding steps, VPN, environment setup

A golden evaluation file `data/eval_questions.json` (10 questions):
- Semantic / paraphrased questions (where dense vector search shines)
- Exact code / identifier queries like `ERR-4021` or `SVC-AUTH-02` (where BM25 & Hybrid shine over pure vector)
- Metadata-scoped questions (`category: policy`)
- Out-of-scope / unanswerable questions (to verify refusal without hallucination)

### 5.2 Core Pipeline Components (`src/langchain_rag/`)
1. **`config.py`**
   - Loads `.env` via `python-dotenv` (env vars override `.env`).
   - Settings dataclass: `provider` (`fake` | `ollama` | `openai`), `chat_model`, `embed_model`, `ollama_base_url`, `openai_api_key`, `openai_base_url`, `docs_dir`, `index_dir`, `chunk_size`, `chunk_overlap`.
   - Fails fast with a clear message if `provider=openai` and `OPENAI_API_KEY` is missing.
2. **`providers.py`**
   - Builds LangChain `Embeddings` and `BaseChatModel` for:
     - `ollama`: `ChatOllama` + `OllamaEmbeddings` (`langchain-ollama`)
     - `openai`: `ChatOpenAI` + `OpenAIEmbeddings` (`langchain-openai`, supports custom `base_url`)
     - `fake`: **Strictly a mechanical pipeline & CI stub** (no hidden synonym cheat tables, no extra ONNX model downloads) — deterministic local token-hashing `Embeddings` + deterministic grounded `BaseChatModel` (extracts overlapping lines with `[chunk_id]` citations or emits the refusal sentence when no overlap exists). Enables instant zero-cost dry-runs and deterministic offline tests; `README.md` explicitly explains that real semantic-vs-BM25-vs-Hybrid lift in `eval` requires switching to `ollama` or `openai`.
3. **`ingest.py`**
   - Safely scans `docs_dir` for `.md` / `.txt` files (enforcing `resolved.is_relative_to(base_dir)`).
   - Splits each document using a two-stage LangChain splitter:
     1. `MarkdownHeaderTextSplitter` (`#`, `##`, `###`) to preserve section hierarchy in metadata (`h1`, `h2`, `h3`).
     2. `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=80` default) to bound token length cleanly.
   - Assigns stable deterministic `chunk_id` (`<stem>#<index>`), `source`, `category`, and `section_path`.
   - Persists dense vectors into local Chroma (`.chroma/` via `langchain-chroma`, resetting collection cleanly on re-ingest to avoid duplicate chunks) AND writes chunk records safely to `.chroma/bm25_corpus.json` (UTF-8 JSON, never `pickle`).
   - Also provides a naive fixed-size splitter helper used by `inspect-chunks` so the learner can visually compare naive vs structure-aware splitting.
4. **`retrieval.py`**
   - Loads Chroma vector store and JSON chunk corpus for BM25 (`rank_bm25.BM25Okapi` with simple Unicode/lowercase + alphanumeric-code tokenizer that preserves tokens like `err-4021` and `sla-99.95`).
   - Supports optional metadata filtering (`category`, `source`) applied consistently to BOTH dense Chroma search and BM25 candidates.
   - Supports optional pre-RRF dense relevance gating (`min_vector_score: float | None = None`, configurable via `RAG_MIN_VECTOR_SCORE` or `--min-vector-score`). No hardcoded provider-specific default threshold is forced because cosine similarity ranges differ across embedding models; `bm25 <= 0` candidates are always dropped.
   - Retrieval modes:
     - `vector`: Chroma similarity search with relevance scores (filtered by `min_vector_score` if provided)
     - `bm25`: BM25Okapi lexical scoring (drops `score <= 0`)
     - `hybrid`: **Reciprocal Rank Fusion (RRF)** combining dense and BM25 ranked lists (`score(d) = sum(1 / (rrf_k + rank_i))`, default `rrf_k=60`).
   - Returns structured `RetrievedChunk` objects (`chunk_id`, `content`, `metadata`, `score`, `vector_rank`, `bm25_rank`).
5. **`rag_chain.py`**
   - Modern LangChain v1 LCEL pipeline (`ChatPromptTemplate` + `Runnable` + `StrOutputParser`) — no deprecated legacy chains.
   - Formats retrieved chunks into numbered evidence blocks tagged with `[chunk_id]`.
   - Enforces a strict grounded system prompt: answer solely from provided context, cite inline `[chunk_id]`, and respond with an explicit refusal message if the context does not contain sufficient evidence. Short-circuits cleanly before calling the LLM whenever retrieval returns zero chunks (e.g., empty BM25 match, unmatched `--category`, or all dense results filtered out by an explicit `--min-vector-score`); otherwise relies on the grounded prompt (and `fake` overlap guard) for out-of-scope refusal.
6. **`eval.py`**
   - Evaluates `data/eval_questions.json` (answerable subset) across `vector`, `bm25`, and `hybrid` at top-`k`, computing:
     - `Hit@K` (whether expected source/section appears in top `k`)
     - `MRR` (Mean Reciprocal Rank)
   - Prints a concise side-by-side comparison table.
7. **`cli.py` & `Makefile`**
   - Subcommands via `python -m langchain_rag`:
     - `ingest [--docs-dir ...] [--chunk-size 500] [--chunk-overlap 80]`
     - `inspect-chunks [--file data/docs/incident_runbook.md]`
     - `retrieve "<query>" [--mode vector|bm25|hybrid] [--k 4] [--category ...] [--min-vector-score ...]`
     - `ask "<query>" [--mode hybrid] [--k 4] [--category ...] [--min-vector-score ...]`
     - `eval [--k 3] [--min-vector-score ...]`
   - `Makefile` shortcuts (`make setup`, `make test`, `make ingest`, `make inspect`, `make eval`, `make demo`).

### 5.3 Testing & Verification Strategy
- **Strictly offline automated verification** (no background Ollama daemon startup or multi-GB model downloads during build unless the user explicitly asks):
  - `pytest` suite under `tests/` running with `RAG_PROVIDER=fake` and temporary directories (`tmp_path`):
    - Path traversal rejection in document loader
    - Header-aware vs naive chunking metadata preservation & deterministic `chunk_id`
    - Chroma ingest + idempotent re-ingest (no duplicate chunks)
    - Retrieval algorithmic invariants: exact code lookup (`ERR-4021`) ranked in BM25/Hybrid; `bm25 <= 0` drop; optional `min_vector_score` gating; metadata filter enforcement; RRF fusion math correctness
    - Grounded generation: inline `[chunk_id]` citation presence, empty-retrieval short-circuit refusal, and out-of-scope refusal
    - Mocked provider wiring tests for `ollama` (`ChatOllama`/`OllamaEmbeddings`) and `openai` (`ChatOpenAI`/`OpenAIEmbeddings`, custom `base_url`, missing `OPENAI_API_KEY` error) so real backends are verified as wired cleanly
    - Eval metric calculations (`Hit@K`, `MRR`)
    - CLI end-to-end smoke execution (`ingest`, `inspect-chunks`, `retrieve`, `ask`, `eval`)
  - Clearly note in `README.md` and final report that live `ollama` / `openai` model quality is verified once the user runs with their chosen provider.
- Security check: verify `.env` is ignored by git, no secret literals in repo, no `pickle` usage, path checks verified by unit test.

---

## 6. Calls Made by Assistant (for User Review)

The following defaults were chosen to keep setup fast, honest, and clean (user may adjust any before approval):
1. **Local directory:** `/Users/ajackti/Downloads/Code/RAG/langchain-rag-example` (sibling category folder next to `Go/`, `Python/`, `ML/`).
2. **GitHub visibility:** Public repo at `https://github.com/AJackTi/langchain-rag-example` (matching existing public repos on `AJackTi`).
3. **`RAG_PROVIDER=fake` contract:** Strictly a mechanical pipeline/CI stub (token-hashing embeddings, no extra ONNX downloads or fake synonym cheat tables); `.env.example` and `README.md` show how to switch to `ollama` (free local) or `openai` (cloud/OpenAI-compatible) to see real semantic-vs-hybrid quality lift.
4. **Optional `--min-vector-score`:** Default `None` (no fragile hardcoded threshold across different embedding models); empty retrieval short-circuits cleanly, and users can experiment with `--min-vector-score` directly via CLI/env.
5. **Verification mode:** Strictly offline during build (`fake` end-to-end + mocked `ollama`/`openai` wiring tests) so we do not start background daemons or download ~2 GB+ of Ollama weights without your go-ahead.
6. **Vector store & sample data:** Local persistent **Chroma** (`.chroma/`, zero Docker) + 4 bilingual Vietnamese/English technical docs with exact codes (`ERR-4021`, `SVC-AUTH-02`, `SLA-99.95`).

---

## 7. Left to the Builder

- Exact Python package version specifiers in `pyproject.toml` verified compatible with Python 3.13.5 at install time (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-ollama`, `langchain-openai`, `rank-bm25`, `python-dotenv`, `pytest`).
- Exact wording of the 4 sample Markdown documents and 10 evaluation questions.
- Terminal output formatting details (plain ASCII/Markdown tables or lightweight formatting without unnecessary heavy UI dependencies).
- Exact structure and examples inside the Vietnamese `README.md` (must cover all 6 RAG concepts + upstream references to `langchain-ai/rag-from-scratch` and LangChain docs).
