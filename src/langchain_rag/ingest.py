"""Path-safe document loading, chunking comparison, and Chroma + JSON ingestion."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.errors import ChromaError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from langchain_rag.config import Settings
from langchain_rag.providers import build_embeddings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "langchain_rag_chunks"
BM25_CORPUS_FILENAME = "bm25_corpus.json"
ALLOWED_EXTENSIONS = frozenset({".md", ".txt"})

_MARKDOWN_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


class UnsafePathError(ValueError):
    """Raised when a document path escapes the allowed base directory."""


@dataclass(frozen=True)
class ChunkRecord:
    """Serialized chunk representation persisted as UTF-8 JSON for BM25."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BM25Corpus:
    """Chunk records plus the Chroma collection that holds their vectors."""

    collection: str
    records: list[ChunkRecord]


@dataclass(frozen=True)
class IngestStats:
    """Summary returned after indexing a document corpus."""

    documents_loaded: int
    chunks_indexed: int
    index_dir: Path
    bm25_corpus_path: Path


def resolve_safe_path(path: Path, base_dir: Path) -> Path:
    """Resolve `path` and guarantee it stays within `base_dir` (blocks `..` & symlinks)."""
    base_resolved = base_dir.resolve()
    target_resolved = path.resolve()
    if not target_resolved.is_relative_to(base_resolved):
        raise UnsafePathError(
            f"Path {path} resolves outside allowed directory {base_dir}."
        )
    return target_resolved


def _infer_category(stem: str) -> str:
    lower = stem.lower()
    if "runbook" in lower or "incident" in lower:
        return "runbook"
    if "policy" in lower or "billing" in lower:
        return "policy"
    if "faq" in lower or "onboarding" in lower:
        return "faq"
    if "arch" in lower:
        return "architecture"
    return "general"


def load_documents(docs_dir: Path) -> list[Document]:
    """Load all `.md` and `.txt` files under `docs_dir` with strict boundary checks."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    base_resolved = docs_dir.resolve()
    docs: list[Document] = []
    seen_resolved: set[Path] = set()

    for entry in sorted(docs_dir.rglob("*")):
        rel_parts = entry.relative_to(docs_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if entry.is_dir() and not entry.is_symlink():
            continue
        if entry.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        resolved = resolve_safe_path(entry, base_resolved)
        if not resolved.is_file() or resolved in seen_resolved:
            continue
        resolved_rel = resolved.relative_to(base_resolved)
        if any(part.startswith(".") for part in resolved_rel.parts):
            continue
        if resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        seen_resolved.add(resolved)

        text = resolved.read_text(encoding="utf-8").strip()
        if not text:
            continue

        rel_posix = resolved_rel.as_posix()
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": rel_posix,
                    "stem": resolved.stem,
                    "category": _infer_category(resolved.stem),
                    "ext": resolved.suffix.lower(),
                },
            )
        )

    return docs


def _safe_chunk_prefix(source: str) -> str:
    """Turn a relative path into a prefix that `[chunk_id]` citations can carry verbatim."""
    rel_stem = unicodedata.normalize("NFC", Path(source).with_suffix("").as_posix())
    return re.sub(r"[^\w./-]+", "_", rel_stem)


def split_documents_structured(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Two-stage structure-aware chunking: Markdown headers -> recursive char splitter."""
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_MARKDOWN_HEADERS,
        strip_headers=False,
    )
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # Files whose prefixes collide (guide.md/guide.txt, "my guide"/"my_guide") get a
    # short hash of their full path appended.
    prefix_counts: dict[str, int] = {}
    for doc in docs:
        prefix = _safe_chunk_prefix(str(doc.metadata.get("source", "unknown")))
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1

    output: list[Document] = []
    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        stem = str(doc.metadata.get("stem") or Path(source).stem)
        category = str(doc.metadata.get("category", "general"))
        ext = str(doc.metadata.get("ext") or Path(source).suffix.lower())
        chunk_prefix = _safe_chunk_prefix(source)
        if prefix_counts[chunk_prefix] > 1:
            short_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:6]
            chunk_prefix = f"{chunk_prefix}_{short_hash}"

        if ext == ".md":
            section_docs = md_splitter.split_text(doc.page_content)
        else:
            section_docs = [Document(page_content=doc.page_content, metadata={})]

        if not section_docs:
            section_docs = [Document(page_content=doc.page_content, metadata={})]

        sub_chunks = char_splitter.split_documents(section_docs)
        for idx, chunk in enumerate(sub_chunks):
            headers = [
                str(chunk.metadata[k]).strip()
                for k in ("h1", "h2", "h3")
                if chunk.metadata.get(k)
            ]
            section_path = " > ".join(headers) if headers else stem
            chunk_id = f"{chunk_prefix}#{idx}"
            meta: dict[str, Any] = {
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "source": source,
                "category": category,
                "section_path": section_path,
            }
            for k in ("h1", "h2", "h3"):
                if chunk.metadata.get(k):
                    meta[k] = str(chunk.metadata[k]).strip()

            output.append(
                Document(page_content=chunk.page_content.strip(), metadata=meta)
            )

    return output


def split_documents_naive(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 0,
) -> list[Document]:
    """Fixed-character naive chunking used for educational side-by-side comparison."""
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator=False,
    )
    output: list[Document] = []
    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        stem = str(doc.metadata.get("stem") or Path(source).stem)
        category = str(doc.metadata.get("category", "general"))
        pieces = splitter.split_text(doc.page_content)
        for idx, piece in enumerate(pieces):
            output.append(
                Document(
                    page_content=piece.strip(),
                    metadata={
                        "chunk_id": f"{stem}#naive-{idx}",
                        "chunk_index": idx,
                        "source": source,
                        "category": category,
                        "section_path": "(none - naive split)",
                    },
                )
            )
    return output


def save_bm25_corpus(chunks: list[Document], path: Path, collection: str) -> None:
    """Atomically persist chunks plus the Chroma collection they match (never pickle)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "collection": collection,
        "chunks": [
            {
                "chunk_id": str(chunk.metadata["chunk_id"]),
                "content": chunk.page_content,
                "metadata": dict(chunk.metadata),
            }
            for chunk in chunks
        ],
    }
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def load_bm25_corpus(path: Path) -> BM25Corpus:
    """Load the persisted chunk records and the name of their Chroma collection."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("collection"), str)
        or not isinstance(raw.get("chunks"), list)
    ):
        raise ValueError(
            f"Corrupted or outdated BM25 corpus file: {path}. "
            "Run `python -m langchain_rag ingest` to rebuild it."
        )
    records: list[ChunkRecord] = []
    for item in raw["chunks"]:
        if not isinstance(item, dict) or "chunk_id" not in item or "content" not in item:
            raise ValueError(f"Corrupted chunk entry in BM25 corpus file: {path}")
        records.append(
            ChunkRecord(
                chunk_id=str(item["chunk_id"]),
                content=str(item["content"]),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return BM25Corpus(collection=raw["collection"], records=records)


def _delete_stale_collections(client: ClientAPI, active: str) -> None:
    """Drop superseded collections; leftovers are harmless and retried on the next ingest."""
    try:
        for name in [c.name for c in client.list_collections()]:
            if name != active and name.startswith(COLLECTION_NAME):
                client.delete_collection(name=name)
    except ChromaError as exc:
        logger.warning("Could not delete a superseded Chroma collection: %s", exc)


def ingest_corpus(
    settings: Settings,
    embeddings: Embeddings | None = None,
) -> IngestStats:
    """Load, structure-chunk, and idempotently index corpus into Chroma + JSON."""
    docs = load_documents(settings.docs_dir)
    if not docs:
        raise ValueError(f"No .md or .txt documents found in {settings.docs_dir}")

    chunks = split_documents_structured(
        docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"Chunking produced 0 chunks from {settings.docs_dir}")

    chunk_ids = [str(c.metadata["chunk_id"]) for c in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk_id detected; aborting ingest before modifying index.")

    emb = embeddings if embeddings is not None else build_embeddings(settings)
    texts = [c.page_content for c in chunks]
    vectors = emb.embed_documents(texts)

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    bm25_path = settings.index_dir / BM25_CORPUS_FILENAME

    # Build the new index beside the old one. Replacing bm25_corpus.json, which names the
    # active collection, is the single commit point: any earlier failure leaves the old
    # vectors and the old BM25 file untouched and still matching each other.
    new_name = f"{COLLECTION_NAME}_{uuid.uuid4().hex[:12]}"
    collection = client.create_collection(
        name=new_name,
        metadata={"hnsw:space": "cosine"},
    )
    try:
        batch_size = client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            collection.add(
                ids=chunk_ids[start:end],
                embeddings=vectors[start:end],
                documents=texts[start:end],
                metadatas=[dict(c.metadata) for c in chunks[start:end]],
            )
        save_bm25_corpus(chunks, bm25_path, collection=new_name)
    except Exception:
        client.delete_collection(name=new_name)
        raise

    _delete_stale_collections(client, active=new_name)

    return IngestStats(
        documents_loaded=len(docs),
        chunks_indexed=len(chunks),
        index_dir=settings.index_dir,
        bm25_corpus_path=bm25_path,
    )
