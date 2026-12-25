# `langchain-rag-example` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish Project #1 (`langchain-rag-example`) as a standalone, lightweight, modern LangChain v1.x Python CLI teaching core RAG fundamentals (chunking, Chroma vector + BM25 hybrid retrieval with RRF, metadata filtering, grounded citations, refusal, and Hit@K/MRR evaluation) at `/Users/ajackti/Downloads/Code/RAG/langchain-rag-example` and `https://github.com/AJackTi/langchain-rag-example`.

**Architecture:** Six small, single-responsibility Python modules under `src/langchain_rag/` (`config`, `providers`, `ingest`, `retrieval`, `rag_chain`, `eval`, `cli`) backed by local persistent Chroma + UTF-8 JSON BM25 corpus storage and a 4-document bilingual VelaCloud corpus with a 10-question golden benchmark. All automated tests run offline with deterministic `RAG_PROVIDER=fake` plus mocked wiring tests for `ollama` and `openai` providers.

**Tech Stack:** Python 3.13.5 (`venv`), `langchain-core>=1.9.0,<2.0.0`, `langchain-text-splitters>=1.2.0,<2.0.0`, `langchain-chroma>=1.2.0,<2.0.0`, `langchain-ollama>=1.2.0,<2.0.0`, `langchain-openai>=1.8.0,<2.0.0`, `rank-bm25>=0.2.2,<1.0.0`, `python-dotenv>=1.2.0,<2.0.0`, `pytest>=9.0.0,<10.0.0`, `git`, `gh`.

**Spec:** [docs/superpowers/specs/2026-12-25-langchain-rag-example-design.md](../specs/2026-12-25-langchain-rag-example-design.md)

## Global Constraints

- Standalone local repo at `/Users/ajackti/Downloads/Code/RAG/langchain-rag-example` and public GitHub repo `https://github.com/AJackTi/langchain-rag-example`; never touch `/Users/ajackti/Downloads/Code/Go/ragflow-example`.
- Python 3.13.5 isolated `.venv` inside the project (no global Anaconda package installs; no `uv` required).
- Modern LangChain v1.x LCEL only (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-ollama`, `langchain-openai`); zero deprecated legacy chains (`RetrievalQA`, `langchain-classic`).
- Three providers via `RAG_PROVIDER`: `fake` (strictly a mechanical pipeline/CI stub — deterministic token-hashing embeddings + overlap extractor LLM, no synonym cheat tables or ONNX downloads), `ollama` (`qwen2.5:3b` + `nomic-embed-text`), and `openai` (supports custom `OPENAI_BASE_URL`).
- Optional `RAG_MIN_VECTOR_SCORE` / `--min-vector-score` defaults to `None`; `bm25 <= 0` candidates are always dropped; zero retrieved chunks short-circuit refusal before invoking the LLM.
- Strict offline verification only during build (do not start Ollama daemon or pull Ollama model weights).
- Security rules: zero hardcoded secrets, `.env` gitignored, `.env.example` placeholders only, UTF-8 JSON for BM25 persistence (zero `pickle`), strict `Path.resolve().is_relative_to(base_dir.resolve())` boundary validation on document paths, CLI-only (no exposed HTTP server).

## Review Focus

1. **Running `retrieve`, `ask`, or `eval` before `ingest` (missing `.chroma/` or `bm25_corpus.json`)**: must raise `IndexNotFoundError` with an actionable message pointing to `ingest` (pinned in Task 3 & Task 5).
2. **Symlink escape or `../` traversal in `docs_dir` or `inspect-chunks --file`**: must raise `UnsafePathError` via resolved boundary check, never reading files outside the allowed base directory (pinned in Task 2 & Task 5).
3. **Stale/duplicate chunks across re-ingest after file edits or deletions**: re-running `ingest` must cleanly reset both Chroma collection and `bm25_corpus.json` so removed documents never reappear (pinned in Task 2).
4. **Invalid configuration (`chunk_overlap >= chunk_size`, invalid `RAG_PROVIDER`, non-numeric `RAG_MIN_VECTOR_SCORE`, missing `OPENAI_API_KEY` when `provider=openai`)**: must fail fast with `ConfigError` (pinned in Task 1).
5. **Headerless `.txt` docs, empty/whitespace queries, zero-match metadata filters, and hyphenated codes/Vietnamese diacritics (`ERR-4021`, `SLA-99.95`, `hoàn tiền`)**: must chunk cleanly without headings, tokenize codes intact, never raise `ZeroDivisionError` in BM25 on empty filtered subsets, and short-circuit safely on empty queries (pinned in Task 2, Task 3 & Task 4).

---

## File Structure

```text
/Users/ajackti/Downloads/Code/RAG/langchain-rag-example/
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── pyproject.toml
├── docs/superpowers/
│   ├── specs/2026-12-25-langchain-rag-example-design.md
│   └── plans/2026-12-25-langchain-rag-example.md
├── data/
│   ├── docs/
│   │   ├── architecture.md
│   │   ├── billing_policy.md
│   │   ├── incident_runbook.md
│   │   └── onboarding_faq.md
│   └── eval_questions.json
├── src/langchain_rag/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── providers.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── rag_chain.py
│   ├── eval.py
│   └── cli.py
└── tests/
    ├── test_config_and_providers.py
    ├── test_ingest.py
    ├── test_retrieval.py
    ├── test_rag_chain.py
    └── test_eval_and_cli.py
```

---

### Task 1: Project Scaffold, Configuration & Providers

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `src/langchain_rag/__init__.py`
- Create: `src/langchain_rag/config.py`
- Create: `src/langchain_rag/providers.py`
- Test: `tests/test_config_and_providers.py`

**Interfaces:**
- Consumes: none (foundation task)
- Produces:
  - `ConfigError(ValueError)` in `langchain_rag.config`
  - `REFUSAL_MESSAGE: str = "Tôi không tìm thấy đủ thông tin trong tài liệu hiện có để trả lời câu hỏi này."` in `langchain_rag.config` (re-exported by `rag_chain.py` to avoid circular imports)
  - `Settings` dataclass in `langchain_rag.config` with fields: `provider: Literal["fake", "ollama", "openai"]`, `chat_model: str`, `embed_model: str`, `ollama_base_url: str`, `openai_api_key: str | None`, `openai_base_url: str | None`, `docs_dir: Path`, `index_dir: Path`, `chunk_size: int`, `chunk_overlap: int`, `min_vector_score: float | None`
  - `load_settings(env_file: Path | None = None) -> Settings` reading env vars: `RAG_PROVIDER`, `RAG_CHAT_MODEL`, `RAG_EMBED_MODEL`, `OLLAMA_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `RAG_DOCS_DIR`, `RAG_INDEX_DIR`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_MIN_VECTOR_SCORE`
  - `FakeHashEmbeddings(Embeddings)` (`dim: int = 128`, deterministic normalized hash vectors)
  - `FakeGroundedChatModel(BaseChatModel)` (extracts matching evidence lines with `[chunk_id]` or emits `REFUSAL_MESSAGE`)
  - `build_embeddings(settings: Settings) -> Embeddings`
  - `build_chat_model(settings: Settings) -> BaseChatModel`

- [ ] **Step 1: Initialize repo scaffold and isolated `.venv`**

Initialize `git init -b main` in `/Users/ajackti/Downloads/Code/RAG/langchain-rag-example`. Create `.gitignore` (ignoring `.env`, `.env.*` except `!.env.example`, `.venv/`, `.chroma/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `*.egg-info/`), `.env.example` (documenting `RAG_PROVIDER=fake`, `ollama`, `openai` with placeholder values only — never real keys), `pyproject.toml` (PEP 621 `src/` layout with exact compatible version ranges from Tech Stack), and `src/langchain_rag/__init__.py`.

Create `.venv` and install editable package:
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```
Expected: `.venv/bin/pytest --version` exits 0.

- [ ] **Step 2: Write failing tests for config validation and provider wiring**

Create `tests/test_config_and_providers.py`:
```python
from pathlib import Path
from unittest.mock import patch
import pytest

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_rag.config import ConfigError, Settings, load_settings
from langchain_rag.providers import (
    FakeGroundedChatModel,
    FakeHashEmbeddings,
    build_chat_model,
    build_embeddings,
)


def test_load_settings_defaults_to_fake(monkeypatch, tmp_path):
    for key in [
        "RAG_PROVIDER", "RAG_CHAT_MODEL", "RAG_EMBED_MODEL",
        "RAG_MIN_VECTOR_SCORE", "OPENAI_API_KEY", "OPENAI_BASE_URL",
    ]:
        monkeypatch.delenv(key, raising=False)
    settings = load_settings(env_file=tmp_path / ".env")
    assert settings.provider == "fake"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 80
    assert settings.min_vector_score is None


def test_load_settings_rejects_invalid_provider(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "unknown")
    with pytest.raises(ConfigError, match="RAG_PROVIDER"):
        load_settings(env_file=tmp_path / ".env")


def test_load_settings_rejects_overlap_ge_chunk_size(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_CHUNK_SIZE", "200")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "200")
    with pytest.raises(ConfigError, match="overlap"):
        load_settings(env_file=tmp_path / ".env")


def test_load_settings_rejects_non_numeric_min_vector_score(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_MIN_VECTOR_SCORE", "not-a-float")
    with pytest.raises(ConfigError, match="RAG_MIN_VECTOR_SCORE"):
        load_settings(env_file=tmp_path / ".env")


def test_load_settings_requires_openai_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        load_settings(env_file=tmp_path / ".env")


def test_fake_embeddings_are_deterministic_and_unit_length():
    emb = FakeHashEmbeddings(dim=64)
    v1 = emb.embed_query("ERR-4021 token timeout")
    v2 = emb.embed_query("ERR-4021 token timeout")
    assert v1 == v2
    assert len(v1) == 64
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_fake_chat_model_cites_matching_chunk_and_refuses_unrelated():
    llm = FakeGroundedChatModel()
    ctx = "[incident_runbook#0] Ma loi ERR-4021 xay ra khi JWT het han."
    ans = llm.invoke([
        SystemMessage(content=f"Context:\n{ctx}"),
        HumanMessage(content="Loi ERR-4021 la gi?"),
    ])
    assert "[incident_runbook#0]" in ans.content

    refusal = llm.invoke([
        SystemMessage(content=f"Context:\n{ctx}"),
        HumanMessage(content="Thoi tiet sao Hoa hom nay the nao?"),
    ])
    assert "không tìm thấy" in refusal.content.lower() or "khong tim thay" in refusal.content.lower()


def test_build_providers_wires_ollama_and_openai_correctly(tmp_path):
    ollama_cfg = Settings(
        provider="ollama",
        chat_model="qwen2.5:3b",
        embed_model="nomic-embed-text",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )
    with patch("langchain_rag.providers.ChatOllama") as m_chat, \
         patch("langchain_rag.providers.OllamaEmbeddings") as m_emb:
        build_chat_model(ollama_cfg)
        build_embeddings(ollama_cfg)
        m_chat.assert_called_once_with(
            model="qwen2.5:3b", base_url="http://127.0.0.1:11434", temperature=0
        )
        m_emb.assert_called_once_with(
            model="nomic-embed-text", base_url="http://127.0.0.1:11434"
        )

    openai_cfg = Settings(
        provider="openai",
        chat_model="gpt-4o-mini",
        embed_model="text-embedding-3-small",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key="sk-test-placeholder",
        openai_base_url="https://api.example.com/v1",
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )
    with patch("langchain_rag.providers.ChatOpenAI") as m_chat, \
         patch("langchain_rag.providers.OpenAIEmbeddings") as m_emb:
        build_chat_model(openai_cfg)
        build_embeddings(openai_cfg)
        m_chat.assert_called_once_with(
            model="gpt-4o-mini",
            api_key="sk-test-placeholder",
            base_url="https://api.example.com/v1",
            temperature=0,
        )
        m_emb.assert_called_once_with(
            model="text-embedding-3-small",
            api_key="sk-test-placeholder",
            base_url="https://api.example.com/v1",
        )
```

- [ ] **Step 3: Run tests to verify failure**

Run: `.venv/bin/pytest tests/test_config_and_providers.py -v`
Expected: FAIL with `ModuleNotFoundError` for `langchain_rag.config`.

- [ ] **Step 4: Implement `src/langchain_rag/config.py` and `src/langchain_rag/providers.py`**

- In `config.py`: implement `ConfigError`, `Settings` dataclass with sensible defaults (`provider="fake"`, `chunk_size=500`, `chunk_overlap=80`, `min_vector_score=None`, default models per provider: `ollama` → `qwen2.5:3b` / `nomic-embed-text`, `openai` → `gpt-4o-mini` / `text-embedding-3-small`, `fake` → `fake-grounded` / `fake-hash-128`), and `load_settings(env_file: Path | None = None) -> Settings` using `dotenv.load_dotenv(..., override=False)` so process env vars always win over `.env`. Validate provider enum, positive `chunk_size`, `0 <= chunk_overlap < chunk_size`, float `RAG_MIN_VECTOR_SCORE`, and non-empty `OPENAI_API_KEY` when `provider == "openai"`.
- In `providers.py`: implement `FakeHashEmbeddings(Embeddings)` (tokenizes lowercase alphanumeric/Unicode/hyphenated tokens, SHA-256 hashes each token into signed bucket index modulo `dim`, L2-normalizes to unit vector), `FakeGroundedChatModel(BaseChatModel)` (parses `[chunk_id] ...` evidence blocks from the system message and selects lines with meaningful token overlap against the user question, emitting inline `[chunk_id]` citations or the standardized refusal string when overlap is zero), plus `build_embeddings(settings)` and `build_chat_model(settings)` dispatching to `Fake*`, `Ollama*`, or `OpenAI*`.

- [ ] **Step 5: Run tests to verify pass**

Run: `.venv/bin/pytest tests/test_config_and_providers.py -v`
Expected: PASS (all 8 tests green).

- [ ] **Step 6: Commit**

```bash
git add .gitignore .env.example pyproject.toml docs/ src/langchain_rag/__init__.py src/langchain_rag/config.py src/langchain_rag/providers.py tests/test_config_and_providers.py
git commit -m "feat: scaffold project, config validation, and RAG providers"
```

---

### Task 2: Sample Bilingual Corpus, Path-Safe Loader, Dual Chunking & Persistence

**Files:**
- Create: `data/docs/architecture.md`
- Create: `data/docs/incident_runbook.md`
- Create: `data/docs/billing_policy.md`
- Create: `data/docs/onboarding_faq.md`
- Create: `data/eval_questions.json`
- Create: `src/langchain_rag/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `Settings` from `langchain_rag.config`; `build_embeddings` from `langchain_rag.providers`
- Produces:
  - `UnsafePathError(ValueError)`
  - `COLLECTION_NAME = "langchain_rag_chunks"`
  - `BM25_CORPUS_FILENAME = "bm25_corpus.json"`
  - `ChunkRecord` dataclass (`chunk_id: str`, `content: str`, `metadata: dict[str, Any]`)
  - `IngestStats` dataclass (`documents_loaded: int`, `chunks_indexed: int`, `index_dir: Path`, `bm25_corpus_path: Path`)
  - `resolve_safe_path(path: Path, base_dir: Path) -> Path`
  - `load_documents(docs_dir: Path) -> list[Document]`
  - `split_documents_structured(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80) -> list[Document]`
  - `split_documents_naive(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 0) -> list[Document]`
  - `save_bm25_corpus(chunks: list[Document], path: Path) -> None`
  - `load_bm25_corpus(path: Path) -> list[ChunkRecord]`
  - `ingest_corpus(settings: Settings, embeddings: Embeddings | None = None) -> IngestStats`

- [ ] **Step 1: Author the 4 bilingual VelaCloud sample docs and 10 golden eval questions**

Create `data/docs/` with 4 concise, rich Vietnamese + English technical Markdown files:
- `architecture.md` (`category: architecture`): VelaCloud microservices, `SVC-AUTH-02`, `SVC-BILL-04`, `SLA-99.95`, p95 latency 180ms, rate limit 120 req/min.
- `incident_runbook.md` (`category: runbook`): `ERR-4021` (JWT clock skew / expired key rotation), `ERR-5088` (Chroma/vector connection pool exhaustion), escalation steps to On-Call Tier 2 within 15 minutes.
- `billing_policy.md` (`category: policy`): Starter/Pro/Enterprise tiers, 14-day refund window, VAT invoice request within 7 business days via `billing@velacloud.example`.
- `onboarding_faq.md` (`category: faq`): Day-1 checklist, WireGuard VPN profile, local dev port rules, staging credentials via Vault.

Create `data/eval_questions.json` with 10 structured items (`id`, `question`, `expected_source`, `expected_substring`, `category_filter`, `query_type` in `["exact_code", "semantic", "policy_filter", "unanswerable"]`, `answerable: bool`): 3 exact-code queries (`ERR-4021`, `ERR-5088`, `SVC-AUTH-02`), 4 semantic/paraphrased Vietnamese queries, 1 category-filtered policy query, and 2 unanswerable out-of-scope queries.

- [ ] **Step 2: Write failing tests for safe loading, chunking, and idempotent Chroma + JSON persistence**

Create `tests/test_ingest.py`:
```python
from pathlib import Path
import pytest

from langchain_rag.config import Settings
from langchain_rag.ingest import (
    BM25_CORPUS_FILENAME,
    UnsafePathError,
    ingest_corpus,
    load_bm25_corpus,
    load_documents,
    resolve_safe_path,
    split_documents_naive,
    split_documents_structured,
)
from langchain_rag.providers import FakeHashEmbeddings


def test_resolve_safe_path_rejects_traversal_and_symlink_escape(tmp_path):
    base = tmp_path / "docs"
    base.mkdir()
    secret = tmp_path / "secret.md"
    secret.write_text("TOP SECRET", encoding="utf-8")

    with pytest.raises(UnsafePathError):
        resolve_safe_path(base / ".." / "secret.md", base)

    link = base / "escape.md"
    link.symlink_to(secret)
    with pytest.raises(UnsafePathError):
        load_documents(base)


def test_structured_chunking_preserves_headers_and_handles_headerless_txt(tmp_path):
    (tmp_path / "incident_runbook.md").write_text(
        "# Runbook\n\n## ERR-4021\nReset signing keys.\n\n## ERR-5088\nScale pool.\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("Plain text without markdown headers.", encoding="utf-8")

    docs = load_documents(tmp_path)
    chunks = split_documents_structured(docs, chunk_size=120, chunk_overlap=20)
    naive = split_documents_naive(docs, chunk_size=120, chunk_overlap=0)

    assert len(chunks) >= 3
    assert len(naive) >= 2
    err_chunks = [c for c in chunks if "ERR-4021" in c.page_content]
    assert err_chunks
    assert err_chunks[0].metadata["source"] == "incident_runbook.md"
    assert err_chunks[0].metadata["category"] == "runbook"
    assert "ERR-4021" in err_chunks[0].metadata["section_path"]
    assert err_chunks[0].metadata["chunk_id"].startswith("incident_runbook#")

    txt_chunks = [c for c in chunks if c.metadata["source"] == "notes.txt"]
    assert len(txt_chunks) == 1
    assert txt_chunks[0].metadata["section_path"] == "notes"


def test_ingest_is_idempotent_and_clears_deleted_docs(tmp_path):
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / ".chroma"
    docs_dir.mkdir()
    doc_a = docs_dir / "billing_policy.md"
    doc_b = docs_dir / "onboarding_faq.md"
    doc_a.write_text("# Billing\n\n## Refund\nHoan tien trong 14 ngay.\n", encoding="utf-8")
    doc_b.write_text("# FAQ\n\n## VPN\nDung WireGuard VPN.\n", encoding="utf-8")

    settings = Settings(
        provider="fake",
        chat_model="fake-grounded",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=docs_dir,
        index_dir=index_dir,
        chunk_size=300,
        chunk_overlap=40,
    )
    emb = FakeHashEmbeddings()
    stats1 = ingest_corpus(settings, embeddings=emb)
    stats2 = ingest_corpus(settings, embeddings=emb)
    assert stats1.chunks_indexed == stats2.chunks_indexed

    # Delete doc_b and re-ingest: old VPN chunk must disappear from both stores
    doc_b.unlink()
    stats3 = ingest_corpus(settings, embeddings=emb)
    assert stats3.documents_loaded == 1
    records = load_bm25_corpus(index_dir / BM25_CORPUS_FILENAME)
    assert all(r.metadata["source"] == "billing_policy.md" for r in records)
```

- [ ] **Step 3: Run tests to verify failure**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError` for `langchain_rag.ingest`.

- [ ] **Step 4: Implement `src/langchain_rag/ingest.py`**

- `resolve_safe_path(path, base_dir)` resolves both paths and raises `UnsafePathError` unless `resolved.is_relative_to(base_resolved)`.
- `load_documents(docs_dir)` reads sorted `.md`/`.txt` files (ignoring dotfiles), validates each via `resolve_safe_path`, and infers `category` from filename stem (`architecture`, `runbook`, `policy`, `faq`, fallback `general`).
- `split_documents_structured`: for `.md` files runs `MarkdownHeaderTextSplitter` (`#`, `##`, `###`, `strip_headers=False`) followed by `RecursiveCharacterTextSplitter`; for `.txt` or headerless docs falls back smoothly to `RecursiveCharacterTextSplitter` with `section_path = stem`. Assigns deterministic `chunk_id = f"{stem}#{idx}"`, `chunk_index`, `source`, `category`, `section_path`.
- `ingest_corpus`: deletes/resets existing Chroma collection (`COLLECTION_NAME`) before adding new chunks with deterministic IDs (`chunk_id`) so re-ingest never leaves duplicates or stale deleted docs, then writes UTF-8 JSON to `index_dir / BM25_CORPUS_FILENAME` (no `pickle`).

- [ ] **Step 5: Run tests to verify pass**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: PASS (all 3 tests green).

- [ ] **Step 6: Commit**

```bash
git add data/ src/langchain_rag/ingest.py tests/test_ingest.py
git commit -m "feat: add sample bilingual corpus, safe loader, chunkers, and Chroma+JSON ingest"
```

---

### Task 3: Hybrid Retrieval Engine (Vector, BM25, RRF & Metadata Filters)

**Files:**
- Create: `src/langchain_rag/retrieval.py`
- Test: `tests/test_retrieval.py`

**Interfaces:**
- Consumes: `Settings` (`config.py`), `build_embeddings` (`providers.py`), `BM25_CORPUS_FILENAME`, `COLLECTION_NAME`, `ChunkRecord`, `load_bm25_corpus` (`ingest.py`)
- Produces:
  - `IndexNotFoundError(FileNotFoundError)`
  - `RetrievalMode = Literal["vector", "bm25", "hybrid"]`
  - `RetrievedChunk` dataclass (`chunk_id: str`, `content: str`, `metadata: dict[str, Any]`, `score: float`, `vector_rank: int | None = None`, `bm25_rank: int | None = None`)
  - `tokenize(text: str) -> list[str]`
  - `reciprocal_rank_fusion(ranked_lists: dict[str, list[RetrievedChunk]], rrf_k: int = 60, top_k: int = 4) -> list[RetrievedChunk]`
  - `HybridRetriever(settings: Settings, embeddings: Embeddings | None = None)` with method:
    `retrieve(query: str, mode: RetrievalMode = "hybrid", k: int = 4, category: str | None = None, source: str | None = None, min_vector_score: float | None = None) -> list[RetrievedChunk]`

- [ ] **Step 1: Write failing tests for tokenization, RRF math, retrieval modes, filtering, and error handling**

Create `tests/test_retrieval.py`:
```python
from pathlib import Path
import pytest

from langchain_rag.config import Settings
from langchain_rag.ingest import ingest_corpus
from langchain_rag.providers import FakeHashEmbeddings
from langchain_rag.retrieval import (
    HybridRetriever,
    IndexNotFoundError,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize,
)


def _make_settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "incident_runbook.md").write_text(
        "# Runbook\n\n## ERR-4021\nLoi ERR-4021 do JWT het han.\n\n"
        "## ERR-5088\nLoi ERR-5088 do het connection pool.\n",
        encoding="utf-8",
    )
    (docs / "billing_policy.md").write_text(
        "# Billing\n\n## Hoan tien\nChinh sach hoan tien trong 14 ngay voi SLA-99.95.\n",
        encoding="utf-8",
    )
    return Settings(
        provider="fake",
        chat_model="fake-grounded",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=docs,
        index_dir=tmp_path / ".chroma",
    )


def test_tokenize_preserves_codes_and_vietnamese_words():
    tokens = tokenize("Lỗi ERR-4021 trên SLA-99.95 và hoàn tiền!")
    assert "err-4021" in tokens
    assert "sla-99.95" in tokens
    assert "hoàn" in tokens
    assert "tiền" in tokens


def test_rrf_boosts_chunk_ranked_high_in_both_lists():
    a = RetrievedChunk("a#0", "A", {}, score=0.9)
    b = RetrievedChunk("b#0", "B", {}, score=0.8)
    c = RetrievedChunk("c#0", "C", {}, score=0.7)
    fused = reciprocal_rank_fusion(
        {"vector": [a, b], "bm25": [b, c]},
        rrf_k=60,
        top_k=3,
    )
    assert fused[0].chunk_id == "b#0"
    assert fused[0].vector_rank == 2
    assert fused[0].bm25_rank == 1
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-9


def test_retriever_raises_index_not_found_before_ingest(tmp_path):
    settings = _make_settings(tmp_path)
    with pytest.raises(IndexNotFoundError, match="ingest"):
        HybridRetriever(settings, embeddings=FakeHashEmbeddings())


def test_bm25_and_hybrid_rank_exact_code_and_respect_filters_and_empty_queries(tmp_path):
    settings = _make_settings(tmp_path)
    emb = FakeHashEmbeddings()
    ingest_corpus(settings, embeddings=emb)
    retriever = HybridRetriever(settings, embeddings=emb)

    # Exact code lookup
    bm25_hits = retriever.retrieve("ERR-4021", mode="bm25", k=3)
    assert bm25_hits and "ERR-4021" in bm25_hits[0].content

    hybrid_hits = retriever.retrieve("ERR-4021", mode="hybrid", k=3)
    assert hybrid_hits and "ERR-4021" in hybrid_hits[0].content

    # BM25 drops <= 0 scores
    assert retriever.retrieve("unicorn spaceship mars", mode="bm25", k=3) == []

    # Metadata filter applied cleanly without ZeroDivisionError on unmatched category
    policy_hits = retriever.retrieve("hoàn tiền", mode="hybrid", k=3, category="policy")
    assert policy_hits and all(h.metadata["category"] == "policy" for h in policy_hits)
    assert retriever.retrieve("ERR-4021", mode="hybrid", k=3, category="nonexistent") == []

    # Optional pre-RRF min_vector_score filters out weak dense matches
    strict_hits = retriever.retrieve("unicorn spaceship mars", mode="vector", k=3, min_vector_score=0.99)
    assert strict_hits == []

    # Whitespace-only query returns empty safely
    assert retriever.retrieve("   ", mode="hybrid", k=3) == []
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/bin/pytest tests/test_retrieval.py -v`
Expected: FAIL with `ModuleNotFoundError` for `langchain_rag.retrieval`.

- [ ] **Step 3: Implement `src/langchain_rag/retrieval.py`**

- `tokenize`: regex matching Unicode word tokens plus embedded hyphens/dots inside codes (e.g., `r"[\w]+(?:[.-][\w]+)*"` with `re.UNICODE`, lowercased).
- `HybridRetriever.__init__`: verifies `index_dir / BM25_CORPUS_FILENAME` exists (raises `IndexNotFoundError` with clear instruction to run `ingest` if absent), loads JSON corpus records and Chroma collection.
- `retrieve`: returns `[]` for empty/whitespace queries or empty filtered subsets; constructs Chroma `filter` dict (`category` / `source`, using `$and` when both set); applies `similarity_search_with_relevance_scores` (filtering `< min_vector_score` when `min_vector_score is not None`); builds `BM25Okapi` over the filtered records and drops `score <= 0`; for `hybrid`, fetches candidate pool `max(k * 3, 10)` from both vector & BM25 and fuses via `reciprocal_rank_fusion(rrf_k=60, top_k=k)`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest tests/test_retrieval.py -v`
Expected: PASS (all 4 tests green).

- [ ] **Step 5: Commit**

```bash
git add src/langchain_rag/retrieval.py tests/test_retrieval.py
git commit -m "feat: implement vector, BM25, and RRF hybrid retriever with metadata filtering"
```

---

### Task 4: Grounded LCEL RAG Chain & Citation Enforcement

**Files:**
- Create: `src/langchain_rag/rag_chain.py`
- Test: `tests/test_rag_chain.py`

**Interfaces:**
- Consumes: `RetrievedChunk`, `RetrievalMode`, `HybridRetriever` (`retrieval.py`); `BaseChatModel` (`langchain_core`)
- Produces:
  - `REFUSAL_MESSAGE: str` (standardized Vietnamese refusal when context lacks evidence)
  - `RAGAnswer` dataclass (`question: str`, `answer: str`, `citations: list[str]`, `retrieved_chunks: list[RetrievedChunk]`, `mode: RetrievalMode`, `refused: bool`)
  - `format_context(chunks: list[RetrievedChunk]) -> str`
  - `extract_citations(text: str, valid_chunk_ids: set[str]) -> list[str]`
  - `build_rag_chain(llm: BaseChatModel) -> Runnable` (pure LangChain v1 LCEL: `ChatPromptTemplate | llm | StrOutputParser()`)
  - `answer_question(question: str, retriever: HybridRetriever, llm: BaseChatModel, mode: RetrievalMode = "hybrid", k: int = 4, category: str | None = None, source: str | None = None, min_vector_score: float | None = None) -> RAGAnswer`

- [ ] **Step 1: Write failing tests for LCEL grounding, citation parsing, and short-circuit refusal**

Create `tests/test_rag_chain.py`:
```python
from unittest.mock import MagicMock

from langchain_rag.config import Settings
from langchain_rag.ingest import ingest_corpus
from langchain_rag.providers import FakeGroundedChatModel, FakeHashEmbeddings
from langchain_rag.rag_chain import (
    REFUSAL_MESSAGE,
    answer_question,
    extract_citations,
    format_context,
)
from langchain_rag.retrieval import HybridRetriever, RetrievedChunk


def test_format_context_and_extract_citations_filters_unknown_ids():
    chunks = [
        RetrievedChunk("doc#0", "Noi dung A", {"source": "doc.md", "section_path": "Sec A"}, 0.9),
        RetrievedChunk("doc#1", "Noi dung B", {"source": "doc.md", "section_path": "Sec B"}, 0.8),
    ]
    ctx = format_context(chunks)
    assert "[doc#0]" in ctx and "[doc#1]" in ctx
    cited = extract_citations("Theo [doc#0], [fake#99], va [doc#0].", {"doc#0", "doc#1"})
    assert cited == ["doc#0"]


def test_answer_question_short_circuits_without_calling_llm_when_empty(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "billing_policy.md").write_text("# Billing\n\n## Refund\n14 ngay.\n", encoding="utf-8")
    settings = Settings(
        provider="fake",
        chat_model="fake-grounded",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=docs,
        index_dir=tmp_path / ".chroma",
    )
    emb = FakeHashEmbeddings()
    ingest_corpus(settings, embeddings=emb)
    retriever = HybridRetriever(settings, embeddings=emb)

    mock_llm = MagicMock()
    res = answer_question("ERR-4021?", retriever, mock_llm, mode="bm25", k=3)
    assert res.refused is True
    assert res.answer == REFUSAL_MESSAGE
    assert res.citations == []
    mock_llm.invoke.assert_not_called()


def test_answer_question_returns_cited_answer_and_refuses_unanswerable(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "incident_runbook.md").write_text(
        "# Runbook\n\n## ERR-4021\nLoi ERR-4021 xay ra khi JWT het han.\n",
        encoding="utf-8",
    )
    settings = Settings(
        provider="fake",
        chat_model="fake-grounded",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=docs,
        index_dir=tmp_path / ".chroma",
    )
    emb = FakeHashEmbeddings()
    ingest_corpus(settings, embeddings=emb)
    retriever = HybridRetriever(settings, embeddings=emb)
    llm = FakeGroundedChatModel()

    ok = answer_question("ERR-4021 la gi?", retriever, llm, mode="hybrid", k=3)
    assert ok.refused is False
    assert ok.citations and ok.citations[0].startswith("incident_runbook#")

    oos = answer_question("Gia vang hom nay bao nhieu?", retriever, llm, mode="hybrid", k=3)
    assert oos.refused is True
    assert oos.citations == []
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/bin/pytest tests/test_rag_chain.py -v`
Expected: FAIL with `ModuleNotFoundError` for `langchain_rag.rag_chain`.

- [ ] **Step 3: Implement `src/langchain_rag/rag_chain.py`**

- Re-export `REFUSAL_MESSAGE` from `langchain_rag.config` so `providers.py` and `rag_chain.py` share one source of truth with zero circular imports.
- `build_rag_chain(llm)` builds a pure LCEL `ChatPromptTemplate.from_messages([("system", ...), ("human", "{question}")]) | llm | StrOutputParser()`.
- `answer_question` retrieves chunks; if `chunks` is empty, immediately returns `RAGAnswer(..., answer=REFUSAL_MESSAGE, citations=[], refused=True)` without calling `llm`. Otherwise invokes LCEL chain, extracts verified inline `[chunk_id]` citations matching retrieved chunk IDs, and marks `refused = (REFUSAL_MESSAGE in answer) or (len(citations) == 0 and "không tìm thấy" in answer.lower())`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest tests/test_rag_chain.py -v`
Expected: PASS (all 3 tests green).

- [ ] **Step 5: Commit**

```bash
git add src/langchain_rag/rag_chain.py src/langchain_rag/providers.py tests/test_rag_chain.py
git commit -m "feat: add LangChain v1 LCEL grounded RAG chain with citations and refusal"
```

---

### Task 5: Retrieval Evaluator, CLI & Makefile

**Files:**
- Create: `src/langchain_rag/eval.py`
- Create: `src/langchain_rag/cli.py`
- Create: `src/langchain_rag/__main__.py`
- Create: `Makefile`
- Test: `tests/test_eval_and_cli.py`

**Interfaces:**
- Consumes: `Settings`, `load_settings` (`config.py`); `build_embeddings`, `build_chat_model` (`providers.py`); `ingest_corpus`, `load_documents`, `split_documents_structured`, `split_documents_naive`, `resolve_safe_path` (`ingest.py`); `HybridRetriever` (`retrieval.py`); `answer_question` (`rag_chain.py`)
- Produces:
  - `EvalCase`, `ModeEvalSummary` dataclasses in `langchain_rag.eval`
  - `load_eval_cases(path: Path) -> list[EvalCase]`
  - `evaluate_mode(cases: list[EvalCase], retriever: HybridRetriever, mode: RetrievalMode, k: int = 3, min_vector_score: float | None = None) -> ModeEvalSummary`
  - `run_evaluation(cases: list[EvalCase], retriever: HybridRetriever, k: int = 3, min_vector_score: float | None = None) -> list[ModeEvalSummary]`
  - `format_eval_table(summaries: list[ModeEvalSummary]) -> str`
  - `main(argv: list[str] | None = None) -> int` in `langchain_rag.cli` supporting subcommands: `ingest`, `inspect-chunks`, `retrieve`, `ask`, `eval`

- [ ] **Step 1: Write failing tests for eval metrics and end-to-end CLI subcommands**

Create `tests/test_eval_and_cli.py`:
```python
from pathlib import Path
from unittest.mock import MagicMock

from langchain_rag.cli import main
from langchain_rag.eval import EvalCase, evaluate_mode, format_eval_table, load_eval_cases
from langchain_rag.retrieval import RetrievedChunk


def test_eval_questions_file_is_valid_and_has_answerable_and_unanswerable():
    cases = load_eval_cases(Path("data/eval_questions.json"))
    assert len(cases) >= 8
    assert any(c.answerable for c in cases)
    assert any(not c.answerable for c in cases)


def test_evaluate_mode_computes_exact_hit_at_k_and_mrr():
    cases = [
        EvalCase("q1", "Q1", "a.md", "alpha", None, "exact_code", True),
        EvalCase("q2", "Q2", "b.md", "beta", None, "semantic", True),
        EvalCase("q3", "Q3", "", "", None, "unanswerable", False),
    ]
    retriever = MagicMock()
    retriever.retrieve.side_effect = [
        [RetrievedChunk("a#0", "contains alpha", {"source": "a.md"}, 0.9)],
        [
            RetrievedChunk("x#0", "other", {"source": "x.md"}, 0.8),
            RetrievedChunk("b#0", "contains beta", {"source": "b.md"}, 0.7),
        ],
    ]
    summary = evaluate_mode(cases, retriever, mode="hybrid", k=3)
    assert summary.total == 2
    assert summary.hits == 2
    assert abs(summary.hit_rate - 1.0) < 1e-9
    assert abs(summary.mrr - 0.75) < 1e-9
    table = format_eval_table([summary])
    assert "hybrid" in table and "0.75" in table


def test_cli_end_to_end_smoke_and_safety_errors(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / ".chroma"))

    # 1. Calling retrieve before ingest fails cleanly (non-zero exit + helpful hint)
    code_before = main(["retrieve", "ERR-4021"])
    assert code_before != 0
    assert "ingest" in capsys.readouterr().err.lower()

    # 2. Path traversal in inspect-chunks fails cleanly
    code_bad_path = main(["inspect-chunks", "--file", "../pyproject.toml"])
    assert code_bad_path != 0
    capsys.readouterr()

    # 3. Full happy path: ingest -> inspect-chunks -> retrieve -> ask -> eval
    assert main(["ingest"]) == 0
    out_ingest = capsys.readouterr().out
    assert "chunks" in out_ingest.lower()

    assert main(["inspect-chunks", "--file", "data/docs/incident_runbook.md"]) == 0
    out_inspect = capsys.readouterr().out
    assert "naive" in out_inspect.lower() and "structured" in out_inspect.lower()

    assert main(["retrieve", "ERR-4021", "--mode", "hybrid", "--k", "3"]) == 0
    out_ret = capsys.readouterr().out
    assert "incident_runbook" in out_ret

    assert main(["ask", "Lỗi ERR-4021 là gì?", "--mode", "hybrid", "--k", "3"]) == 0
    out_ask = capsys.readouterr().out
    assert "[incident_runbook#" in out_ask

    assert main(["eval", "--k", "3"]) == 0
    out_eval = capsys.readouterr().out
    assert "vector" in out_eval and "bm25" in out_eval and "hybrid" in out_eval
    assert "MRR" in out_eval
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/bin/pytest tests/test_eval_and_cli.py -v`
Expected: FAIL with `ModuleNotFoundError` for `langchain_rag.cli`.

- [ ] **Step 3: Implement `eval.py`, `cli.py`, `__main__.py`, and `Makefile`**

- `eval.py`: computes `Hit@K` (a hit occurs if a retrieved chunk in top `k` matches `expected_source` AND contains `expected_substring` case-insensitively) and `MRR` (`1 / first_hit_rank`, `0.0` if missed) over answerable cases across `("vector", "bm25", "hybrid")`, plus `format_eval_table` rendering a crisp aligned Markdown/ASCII table.
- `cli.py`: `argparse` CLI with `ingest`, `inspect-chunks`, `retrieve`, `ask`, `eval`; catches `ConfigError`, `UnsafePathError`, `IndexNotFoundError`, prints clean Vietnamese/English diagnostics to `stderr`, and returns non-zero exit codes cleanly without ugly tracebacks.
- `__main__.py`: calls `raise SystemExit(main())`.
- `Makefile`: `setup`, `test`, `ingest`, `inspect`, `eval`, `demo`.

- [ ] **Step 4: Run full test suite**

Run: `.venv/bin/pytest -v`
Expected: PASS (all tests across all 5 test files green).

- [ ] **Step 5: Commit**

```bash
git add src/langchain_rag/eval.py src/langchain_rag/cli.py src/langchain_rag/__main__.py Makefile tests/test_eval_and_cli.py
git commit -m "feat: add retrieval evaluator, CLI subcommands, and Makefile"
```

---

### Task 6: Vietnamese RAG Learning Guide (`README.md`), Security Verification & GitHub Publish

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: all CLI commands and `Makefile` targets from Tasks 1–5
- Produces: complete Vietnamese learning documentation and live public GitHub repository `https://github.com/AJackTi/langchain-rag-example`

- [ ] **Step 1: Write comprehensive Vietnamese `README.md`**

Include:
1. Tổng quan & vị trí trong lộ trình học RAG (Dự án #1/8: Core RAG với LangChain v1.x).
2. 6 kiến thức RAG cốt lõi được minh họa trong repo (Document Ingestion & Metadata, Structure-aware vs Naive Chunking, Dense Embeddings & Chroma, BM25 + Hybrid RRF Search, Grounded Prompting + Citations + Refusal, Retrieval Evaluation `Hit@K` / `MRR`).
3. Hướng dẫn cài đặt 3 bước (`.venv`, chạy ngay với `RAG_PROVIDER=fake`, cách chuyển sang `ollama` local miễn phí trên M1 Pro 16 GB RAM, hoặc `openai` / Gemini / OpenRouter qua `OPENAI_BASE_URL`), ghi rõ lưu ý minh bạch rằng `fake` chỉ là stub chạy thử pipeline còn `ollama`/`openai` mới phản ánh chất lượng semantic thật khi chạy `eval`.
4. 5 bài thực hành từng bước kèm lệnh chạy sẵn (`ingest`, `inspect-chunks`, `retrieve --mode vector|bm25|hybrid`, `ask`, `eval`, `--min-vector-score`, `--category`).
5. Tham chiếu chính thức tới [langchain-ai/rag-from-scratch](https://github.com/langchain-ai/rag-from-scratch) và tài liệu LangChain RAG v1.

- [ ] **Step 2: Run full Verification & Security Check**

Run:
```bash
.venv/bin/pytest -v
.venv/bin/python -m langchain_rag ingest
.venv/bin/python -m langchain_rag inspect-chunks --file data/docs/incident_runbook.md
.venv/bin/python -m langchain_rag retrieve "ERR-4021" --mode hybrid --k 3
.venv/bin/python -m langchain_rag ask "Lỗi ERR-4021 xử lý thế nào?" --mode hybrid --k 3
.venv/bin/python -m langchain_rag eval --k 3
```
Security Verification Checklist (per `mandatory-secure-web-skills`):
- Confirm no secrets/API keys exist in tracked files (`git grep -E 'sk-|AIza|ghp_'` returns empty).
- Confirm `.env`, `.venv/`, `.chroma/` are untracked/ignored (`git status`).
- Confirm zero `pickle` usage (`git grep pickle` returns empty).
- Confirm path traversal & symlink escape tests pass (`tests/test_ingest.py`, `tests/test_eval_and_cli.py`).
- Confirm no network server is opened (CLI-only; zero `0.0.0.0` listeners).

- [ ] **Step 3: Commit `README.md`, create GitHub repo `AJackTi/langchain-rag-example`, and push**

```bash
git add README.md
git commit -m "docs: add Vietnamese RAG learning guide and upstream references"
gh repo create AJackTi/langchain-rag-example --public --source=. --remote=origin --push --description "Project #1: Core RAG learning lab with LangChain v1.x (Chunking, Chroma, BM25+RRF Hybrid, Citations, Eval)"
gh repo view AJackTi/langchain-rag-example --json url,defaultBranchRef
```
Expected: `https://github.com/AJackTi/langchain-rag-example` exists with `main` branch pushed and clean working tree.
