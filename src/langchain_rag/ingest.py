"""Path-safe document loading, chunking comparison, and Chroma + JSON ingestion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from langchain_rag.config import Settings
from langchain_rag.providers import build_embeddings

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

    for entry in sorted(docs_dir.rglob("*")):
        rel_parts = entry.relative_to(docs_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if entry.is_dir() and not entry.is_symlink():
            continue
        if entry.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        resolved = resolve_safe_path(entry, base_resolved)
        if not resolved.is_file():
            continue
        resolved_rel = resolved.relative_to(base_resolved)
        if any(part.startswith(".") for part in resolved_rel.parts):
            continue
        if resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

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

    # Compute collision-free chunk prefixes: use relative stem unless two files share
    # the same relative stem with different extensions (e.g. guide.md and guide.txt).
    rel_stem_counts: dict[str, int] = {}
    for doc in docs:
        src = str(doc.metadata.get("source", "unknown"))
        rel_stem = Path(src).with_suffix("").as_posix()
        rel_stem_counts[rel_stem] = rel_stem_counts.get(rel_stem, 0) + 1

    output: list[Document] = []
    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        stem = str(doc.metadata.get("stem") or Path(source).stem)
        category = str(doc.metadata.get("category", "general"))
        ext = str(doc.metadata.get("ext") or Path(source).suffix.lower())
        rel_stem = Path(source).with_suffix("").as_posix()
        raw_prefix = source if rel_stem_counts.get(rel_stem, 0) > 1 else rel_stem
        chunk_prefix = "_".join(raw_prefix.split())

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


def save_bm25_corpus(chunks: list[Document], path: Path) -> None:
    """Persist chunk records as safe UTF-8 JSON (never pickle) via atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "chunk_id": str(chunk.metadata["chunk_id"]),
            "content": chunk.page_content,
            "metadata": dict(chunk.metadata),
        }
        for chunk in chunks
    ]
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def load_bm25_corpus(path: Path) -> list[ChunkRecord]:
    """Load persisted UTF-8 JSON chunk records for BM25 indexing."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Corrupted BM25 corpus file (expected JSON list): {path}")
    records: list[ChunkRecord] = []
    for item in raw:
        if not isinstance(item, dict) or "chunk_id" not in item or "content" not in item:
            raise ValueError(f"Corrupted chunk entry in BM25 corpus file: {path}")
        records.append(
            ChunkRecord(
                chunk_id=str(item["chunk_id"]),
                content=str(item["content"]),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return records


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
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(settings.index_dir))
    existing_names = {c.name for c in client.list_collections()}
    if COLLECTION_NAME in existing_names:
        client.delete_collection(name=COLLECTION_NAME)

    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=emb,
        collection_metadata={"hnsw:space": "cosine"},
    )
    vectorstore.add_documents(
        documents=chunks,
        ids=chunk_ids,
    )

    bm25_path = settings.index_dir / BM25_CORPUS_FILENAME
    save_bm25_corpus(chunks, bm25_path)

    return IngestStats(
        documents_loaded=len(docs),
        chunks_indexed=len(chunks),
        index_dir=settings.index_dir,
        bm25_corpus_path=bm25_path,
    )
