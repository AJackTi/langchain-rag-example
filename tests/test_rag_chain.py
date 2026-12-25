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
        RetrievedChunk(
            "doc#0", "Noi dung A", {"source": "doc.md", "section_path": "Sec A"}, 0.9
        ),
        RetrievedChunk(
            "doc#1", "Noi dung B", {"source": "doc.md", "section_path": "Sec B"}, 0.8
        ),
    ]
    ctx = format_context(chunks)
    assert "[doc#0]" in ctx and "[doc#1]" in ctx
    cited = extract_citations("Theo [doc#0], [fake#99], va [doc#0].", {"doc#0", "doc#1"})
    assert cited == ["doc#0"]


def test_answer_question_short_circuits_without_calling_llm_when_empty(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "billing_policy.md").write_text(
        "# Billing\n\n## Refund\n14 ngay.\n", encoding="utf-8"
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


def test_fake_chat_refuses_in_domain_brand_name_out_of_scope_question(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "architecture.md").write_text(
        "# Kiến trúc hệ thống VelaCloud\n\n"
        "VelaCloud là nền tảng API quản trị dữ liệu và phân tích thời gian thực.\n",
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

    res = answer_question(
        "VelaCloud có trung tâm dữ liệu trên sao Hỏa không?",
        retriever,
        llm,
        mode="hybrid",
        k=3,
    )
    assert res.refused is True
    assert res.citations == []
