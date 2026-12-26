"""Vector, BM25, and Reciprocal Rank Fusion (RRF) hybrid retrieval engine."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

import chromadb
from chromadb.errors import ChromaError
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from langchain_rag.config import ConfigError, Settings
from langchain_rag.ingest import (
    BM25_CORPUS_FILENAME,
    ChunkRecord,
    load_bm25_corpus,
)
from langchain_rag.providers import build_embeddings

RetrievalMode = Literal["vector", "bm25", "hybrid"]

_TOKEN_PATTERN = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)


class IndexNotFoundError(FileNotFoundError):
    """Raised when retrieval is attempted before ingesting the document corpus."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk with score and optional component ranks."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None


def tokenize(text: str) -> list[str]:
    """Unicode-aware tokenizer that preserves hyphenated/dotted codes like `err-4021`."""
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(unicodedata.normalize("NFC", text))]


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 4,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked retrieval lists via Reciprocal Rank Fusion (RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be > 0")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}
    ranks_by_id: dict[str, dict[str, int]] = {}

    for list_name, items in ranked_lists.items():
        for rank, item in enumerate(items, start=1):
            cid = item.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            chunks_by_id.setdefault(cid, item)
            ranks_by_id.setdefault(cid, {})[list_name] = rank

    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], cid),
    )[:top_k]

    fused: list[RetrievedChunk] = []
    for cid in ordered_ids:
        base = chunks_by_id[cid]
        ranks = ranks_by_id[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                content=base.content,
                metadata=base.metadata,
                score=scores[cid],
                vector_rank=ranks.get("vector"),
                bm25_rank=ranks.get("bm25"),
            )
        )
    return fused


class HybridRetriever:
    """Unified retriever supporting dense Vector, lexical BM25, and Hybrid RRF modes."""

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.settings = settings
        bm25_path = settings.index_dir / BM25_CORPUS_FILENAME
        if not bm25_path.is_file():
            raise IndexNotFoundError(
                f"Index not found at '{settings.index_dir}'. "
                "Run `python -m langchain_rag ingest` first."
            )

        corpus = load_bm25_corpus(bm25_path)
        self.records: list[ChunkRecord] = corpus.records
        if not self.records:
            raise IndexNotFoundError(
                f"Index at '{settings.index_dir}' contains 0 chunks. "
                "Run `python -m langchain_rag ingest` first."
            )

        client = chromadb.PersistentClient(path=str(settings.index_dir))
        existing = {c.name for c in client.list_collections()}
        if corpus.collection not in existing:
            raise IndexNotFoundError(
                f"Chroma collection '{corpus.collection}' missing in '{settings.index_dir}'. "
                "Run `python -m langchain_rag ingest` first."
            )
        chroma_count = client.get_collection(corpus.collection).count()
        if chroma_count != len(self.records):
            raise IndexNotFoundError(
                f"Chroma index ({chroma_count} chunks) is out of sync with BM25 corpus "
                f"({len(self.records)} chunks). Run `python -m langchain_rag ingest` to rebuild."
            )

        emb = embeddings if embeddings is not None else build_embeddings(settings)
        self.vectorstore = Chroma(
            client=client,
            collection_name=corpus.collection,
            embedding_function=emb,
        )

        # Build BM25 once over the full corpus with Lucene-style non-negative IDF
        # so small corpora (1-2 chunks) never produce negative scores for exact hits,
        # and guard against empty tokenized corpora (e.g., punctuation-only files).
        tokenized_corpus = [tokenize(rec.content) for rec in self.records]
        if any(tokenized_corpus):
            self._bm25: BM25Okapi | None = BM25Okapi(tokenized_corpus)
            n_docs = len(self.records)
            doc_freqs = self._bm25.doc_freqs
            term_doc_counts: dict[str, int] = {}
            for freqs in doc_freqs:
                for term in freqs:
                    term_doc_counts[term] = term_doc_counts.get(term, 0) + 1
            self._bm25.idf = {
                term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for term, df in term_doc_counts.items()
            }
        else:
            self._bm25 = None

    def _matches_filter(
        self,
        metadata: dict[str, Any],
        category: str | None,
        source: str | None,
    ) -> bool:
        if category is not None and metadata.get("category") != category:
            return False
        if source is not None and metadata.get("source") != source:
            return False
        return True

    @staticmethod
    def _build_chroma_filter(
        category: str | None,
        source: str | None,
    ) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if category is not None:
            clauses.append({"category": category})
        if source is not None:
            clauses.append({"source": source})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _retrieve_vector(
        self,
        query: str,
        k: int,
        matching_count: int,
        category: str | None,
        source: str | None,
        min_vector_score: float | None,
    ) -> list[RetrievedChunk]:
        if matching_count <= 0 or k <= 0:
            return []
        fetch_k = min(k, matching_count)
        where = self._build_chroma_filter(category, source)
        try:
            raw_hits = self.vectorstore.similarity_search_with_score(
                query,
                k=fetch_k,
                filter=where,
            )
        except ChromaError as exc:
            if "dimension" in str(exc).lower():
                raise IndexNotFoundError(
                    "Embedding dimension mismatch with existing Chroma index. "
                    "Re-run `python -m langchain_rag ingest` after changing RAG_PROVIDER or RAG_EMBED_MODEL."
                ) from exc
            raise
        results: list[RetrievedChunk] = []
        rank = 0
        for doc, distance in raw_hits:
            # Collection uses hnsw:space="cosine", so Chroma returns cosine distance (1 - cos_sim).
            score_val = 1.0 - float(distance)
            if min_vector_score is not None and score_val < min_vector_score:
                continue
            rank += 1
            cid = str(doc.metadata.get("chunk_id", f"unknown#{rank}"))
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    content=doc.page_content,
                    metadata=dict(doc.metadata),
                    score=score_val,
                    vector_rank=rank,
                )
            )
        return results

    def _retrieve_bm25(
        self,
        query: str,
        k: int,
        category: str | None,
        source: str | None,
    ) -> list[RetrievedChunk]:
        if k <= 0 or self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scored_pairs: list[tuple[float, ChunkRecord]] = []
        for rec, score in zip(self.records, raw_scores):
            score_val = float(score)
            if score_val <= 0.0:
                continue
            if not self._matches_filter(rec.metadata, category, source):
                continue
            scored_pairs.append((score_val, rec))

        scored_pairs.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        results: list[RetrievedChunk] = []
        for rank, (score_val, rec) in enumerate(scored_pairs[:k], start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=rec.chunk_id,
                    content=rec.content,
                    metadata=dict(rec.metadata),
                    score=score_val,
                    bm25_rank=rank,
                )
            )
        return results

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        k: int = 4,
        category: str | None = None,
        source: str | None = None,
        min_vector_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using `vector`, `bm25`, or `hybrid` (RRF)."""
        if mode not in ("vector", "bm25", "hybrid"):
            raise ValueError(
                f"Invalid retrieval mode={mode!r}. Expected 'vector', 'bm25', or 'hybrid'."
            )
        if not query or not query.strip() or k <= 0:
            return []

        matching_count = sum(
            1
            for rec in self.records
            if self._matches_filter(rec.metadata, category, source)
        )
        if matching_count == 0:
            return []

        effective_threshold = (
            min_vector_score
            if min_vector_score is not None
            else self.settings.min_vector_score
        )
        if effective_threshold is not None and not math.isfinite(effective_threshold):
            raise ConfigError(
                f"Invalid min_vector_score={effective_threshold!r}. Must be a finite float."
            )

        if mode == "vector":
            return self._retrieve_vector(
                query, k, matching_count, category, source, effective_threshold
            )
        if mode == "bm25":
            return self._retrieve_bm25(query, k, category, source)

        candidate_k = min(max(k * 3, 10), matching_count)
        vector_hits = self._retrieve_vector(
            query, candidate_k, matching_count, category, source, effective_threshold
        )
        bm25_hits = self._retrieve_bm25(query, candidate_k, category, source)
        if not vector_hits and not bm25_hits:
            return []
        return reciprocal_rank_fusion(
            {"vector": vector_hits, "bm25": bm25_hits},
            rrf_k=60,
            top_k=k,
        )
