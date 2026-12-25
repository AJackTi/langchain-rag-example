import chromadb
import pytest

from langchain_rag.config import Settings
from langchain_rag.ingest import (
    BM25_CORPUS_FILENAME,
    COLLECTION_NAME,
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
    (tmp_path / "notes.txt").write_text(
        "Plain text without markdown headers.", encoding="utf-8"
    )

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

    client = chromadb.PersistentClient(path=str(index_dir))
    assert client.get_collection(COLLECTION_NAME).count() == stats2.chunks_indexed

    # Delete doc_b and re-ingest: old VPN chunk must disappear from both stores
    doc_b.unlink()
    stats3 = ingest_corpus(settings, embeddings=emb)
    assert stats3.documents_loaded == 1
    records = load_bm25_corpus(index_dir / BM25_CORPUS_FILENAME)
    assert all(r.metadata["source"] == "billing_policy.md" for r in records)

    col_after = client.get_collection(COLLECTION_NAME)
    assert col_after.count() == stats3.chunks_indexed
    metadatas = col_after.get(include=["metadatas"])["metadatas"]
    assert metadatas and all(m["source"] == "billing_policy.md" for m in metadatas)


def test_ingest_handles_duplicate_stems_in_subdirs_and_mixed_extensions(tmp_path):
    docs_dir = tmp_path / "docs"
    (docs_dir / "team_a").mkdir(parents=True)
    (docs_dir / "team_b").mkdir(parents=True)
    (docs_dir / "team_a" / "guide.md").write_text("# Team A\nContent A.\n", encoding="utf-8")
    (docs_dir / "team_b" / "guide.md").write_text("# Team B\nContent B.\n", encoding="utf-8")
    (docs_dir / "team_a" / "guide.txt").write_text("Plain text A.", encoding="utf-8")

    settings = Settings(
        provider="fake",
        chat_model="fake-grounded",
        embed_model="fake-hash-128",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=docs_dir,
        index_dir=tmp_path / ".chroma",
    )
    stats = ingest_corpus(settings, embeddings=FakeHashEmbeddings())
    assert stats.documents_loaded == 3
    records = load_bm25_corpus(settings.index_dir / BM25_CORPUS_FILENAME)
    ids = [r.chunk_id for r in records]
    assert len(ids) == len(set(ids)) == stats.chunks_indexed


def test_load_documents_blocks_internal_symlink_to_dotfile_or_non_text(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "valid.md").write_text("# Valid\nHello.\n", encoding="utf-8")
    hidden = docs_dir / ".secret.md"
    hidden.write_text("SECRET TOKEN", encoding="utf-8")
    binary = docs_dir / "blob.bin"
    binary.write_text("RAW BINARY", encoding="utf-8")
    (docs_dir / "link_hidden.md").symlink_to(hidden)
    (docs_dir / "link_binary.md").symlink_to(binary)

    docs = load_documents(docs_dir)
    sources = [d.metadata["source"] for d in docs]
    assert sources == ["valid.md"]
