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
    strict_hits = retriever.retrieve(
        "unicorn spaceship mars", mode="vector", k=3, min_vector_score=0.99
    )
    assert strict_hits == []

    # Whitespace-only query returns empty safely
    assert retriever.retrieve("   ", mode="hybrid", k=3) == []


def test_retriever_handles_punctuation_only_corpus_without_zero_division(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "symbols.txt").write_text("--- !!! ???", encoding="utf-8")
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
    assert retriever.retrieve("anything", mode="bm25", k=3) == []


def test_retriever_raises_actionable_error_on_embedding_dimension_mismatch(tmp_path):
    settings = _make_settings(tmp_path)
    ingest_corpus(settings, embeddings=FakeHashEmbeddings(dim=64))
    retriever = HybridRetriever(settings, embeddings=FakeHashEmbeddings(dim=128))
    with pytest.raises(IndexNotFoundError, match="ingest"):
        retriever.retrieve("ERR-4021", mode="vector", k=3)


def test_retriever_rejects_nan_min_vector_score(tmp_path):
    from langchain_rag.config import ConfigError

    settings = _make_settings(tmp_path)
    emb = FakeHashEmbeddings()
    ingest_corpus(settings, embeddings=emb)
    retriever = HybridRetriever(settings, embeddings=emb)
    with pytest.raises(ConfigError, match="min_vector_score"):
        retriever.retrieve("ERR-4021", mode="vector", k=3, min_vector_score=float("nan"))
