import unicodedata

import chromadb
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
from langchain_rag.rag_chain import extract_citations
from langchain_rag.retrieval import HybridRetriever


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
    corpus = load_bm25_corpus(index_dir / BM25_CORPUS_FILENAME)
    assert [c.name for c in client.list_collections()] == [corpus.collection]
    assert client.get_collection(corpus.collection).count() == stats2.chunks_indexed

    # Delete doc_b and re-ingest: old VPN chunk must disappear from both stores
    doc_b.unlink()
    stats3 = ingest_corpus(settings, embeddings=emb)
    assert stats3.documents_loaded == 1
    corpus = load_bm25_corpus(index_dir / BM25_CORPUS_FILENAME)
    assert all(r.metadata["source"] == "billing_policy.md" for r in corpus.records)

    col_after = client.get_collection(corpus.collection)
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
    records = load_bm25_corpus(settings.index_dir / BM25_CORPUS_FILENAME).records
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


class _BrokenEmbeddings(FakeHashEmbeddings):
    def embed_documents(self, texts):
        raise RuntimeError("provider offline")


def _two_doc_index(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "alpha.md").write_text("# Alpha\nalpha refund policy\n", encoding="utf-8")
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
    ingest_corpus(settings, embeddings=FakeHashEmbeddings())
    return settings, docs


@pytest.mark.parametrize("failure", ["embed", "second_batch", "bm25_write"])
def test_failed_reingest_keeps_old_vectors_and_bm25_consistent(
    tmp_path, monkeypatch, failure
):
    settings, docs = _two_doc_index(tmp_path)
    bm25_path = settings.index_dir / BM25_CORPUS_FILENAME
    before = bm25_path.read_bytes()
    (docs / "beta.md").write_text("# Beta\nbeta text\n", encoding="utf-8")

    emb = FakeHashEmbeddings()
    if failure == "embed":
        emb = _BrokenEmbeddings()
    elif failure == "second_batch":
        monkeypatch.setattr(
            "chromadb.api.client.Client.get_max_batch_size", lambda self: 1
        )
        real_add = chromadb.Collection.add
        calls = []

        def flaky_add(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("disk full")
            return real_add(self, *args, **kwargs)

        monkeypatch.setattr(chromadb.Collection, "add", flaky_add)
    else:
        def broken_replace(self, target):
            raise OSError("disk full")

        monkeypatch.setattr("pathlib.Path.replace", broken_replace)

    with pytest.raises((RuntimeError, OSError)):
        ingest_corpus(settings, embeddings=emb)
    monkeypatch.undo()

    assert bm25_path.read_bytes() == before
    retriever = HybridRetriever(settings, embeddings=FakeHashEmbeddings())
    for mode in ("vector", "bm25"):
        hits = retriever.retrieve("alpha", mode=mode, k=5)
        assert [h.metadata["source"] for h in hits] == ["alpha.md"]
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    collections = client.list_collections()
    assert [c.count() for c in collections] == [len(retriever.records)]


def test_ingest_splits_large_corpora_into_chroma_batches(tmp_path, monkeypatch):
    settings, docs = _two_doc_index(tmp_path)
    for i in range(6):
        (docs / f"extra{i}.md").write_text(f"# Extra {i}\ntext {i}\n", encoding="utf-8")
    monkeypatch.setattr("chromadb.api.client.Client.get_max_batch_size", lambda self: 3)
    sizes = []
    real_add = chromadb.Collection.add

    def recording_add(self, *args, **kwargs):
        sizes.append(len(kwargs["ids"]))
        return real_add(self, *args, **kwargs)

    monkeypatch.setattr(chromadb.Collection, "add", recording_add)
    stats = ingest_corpus(settings, embeddings=FakeHashEmbeddings())
    assert stats.chunks_indexed == 7
    assert sizes == [3, 3, 1]


def test_retriever_reports_outdated_index_format(tmp_path):
    settings, _ = _two_doc_index(tmp_path)
    (settings.index_dir / BM25_CORPUS_FILENAME).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="ingest"):
        HybridRetriever(settings, embeddings=FakeHashEmbeddings())


@pytest.mark.parametrize("name", ["a, b.md", "[v2] a.md", "a#1; (x).md"])
def test_chunk_ids_from_awkward_filenames_can_be_cited(tmp_path, name):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / name).write_text("# T\nbody\n", encoding="utf-8")
    chunk_id = split_documents_structured(load_documents(docs))[0].metadata["chunk_id"]
    assert extract_citations(f"Fact [{chunk_id}].", {chunk_id}) == [chunk_id]


def test_bm25_matches_decomposed_vietnamese_query(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\nhoàn tiền\n", encoding="utf-8")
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
    ingest_corpus(settings, embeddings=FakeHashEmbeddings())
    retriever = HybridRetriever(settings, embeddings=FakeHashEmbeddings())
    query = unicodedata.normalize("NFD", "hoàn tiền")
    assert query != "hoàn tiền"
    assert retriever.retrieve(query, mode="bm25", k=1)


def test_ingest_deduplicates_symlink_and_disambiguates_space_vs_underscore(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "ok.md").write_text("# OK\nBase.\n", encoding="utf-8")
    (docs / "alias.md").symlink_to(docs / "ok.md")
    (docs / "my guide.md").write_text("# Space\nA.\n", encoding="utf-8")
    (docs / "my_guide.md").write_text("# Underscore\nB.\n", encoding="utf-8")
    loaded = load_documents(docs)
    assert [d.metadata["source"] for d in loaded] == ["ok.md", "my guide.md", "my_guide.md"]
    ids = [c.metadata["chunk_id"] for c in split_documents_structured(loaded)]
    assert len(ids) == len(set(ids)) == 3
