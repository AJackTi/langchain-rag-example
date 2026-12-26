"""Command-line interface for langchain-rag-example."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from langchain_core.documents import Document

from langchain_rag.config import ConfigError, Settings, load_settings
from langchain_rag.eval import format_eval_table, load_eval_cases, run_evaluation
from langchain_rag.ingest import (
    UnsafePathError,
    ingest_corpus,
    resolve_safe_path,
    split_documents_naive,
    split_documents_structured,
)
from langchain_rag.providers import build_chat_model, build_embeddings
from langchain_rag.rag_chain import answer_question
from langchain_rag.retrieval import HybridRetriever, IndexNotFoundError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langchain-rag",
        description="Core RAG learning CLI powered by modern LangChain v1.x.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser(
        "ingest", help="Load, structure-chunk, and index docs into Chroma + BM25 JSON."
    )
    p_ingest.add_argument("--docs-dir", type=Path, default=None)
    p_ingest.add_argument("--chunk-size", type=int, default=None)
    p_ingest.add_argument("--chunk-overlap", type=int, default=None)

    p_inspect = sub.add_parser(
        "inspect-chunks",
        help="Compare naive fixed-size chunking vs Markdown header-aware chunking.",
    )
    p_inspect.add_argument(
        "--file",
        type=Path,
        default=Path("data/docs/incident_runbook.md"),
        help="Path to a document inside RAG_DOCS_DIR.",
    )
    p_inspect.add_argument("--chunk-size", type=int, default=350)
    p_inspect.add_argument("--chunk-overlap", type=int, default=50)

    p_ret = sub.add_parser(
        "retrieve", help="Inspect top-K retrieved chunks and scores/ranks."
    )
    p_ret.add_argument("query", type=str)
    p_ret.add_argument(
        "--mode", choices=("vector", "bm25", "hybrid"), default="hybrid"
    )
    p_ret.add_argument("--k", type=int, default=4)
    p_ret.add_argument("--category", type=str, default=None)
    p_ret.add_argument("--source", type=str, default=None)
    p_ret.add_argument("--min-vector-score", type=float, default=None)

    p_ask = sub.add_parser(
        "ask", help="Run full RAG (retrieve -> grounded prompt -> cited answer)."
    )
    p_ask.add_argument("query", type=str)
    p_ask.add_argument(
        "--mode", choices=("vector", "bm25", "hybrid"), default="hybrid"
    )
    p_ask.add_argument("--k", type=int, default=4)
    p_ask.add_argument("--category", type=str, default=None)
    p_ask.add_argument("--source", type=str, default=None)
    p_ask.add_argument("--min-vector-score", type=float, default=None)

    p_eval = sub.add_parser(
        "eval", help="Benchmark vector vs bm25 vs hybrid (Hit@K and MRR)."
    )
    p_eval.add_argument(
        "--eval-file", type=Path, default=Path("data/eval_questions.json")
    )
    p_eval.add_argument("--k", type=int, default=3)
    p_eval.add_argument("--min-vector-score", type=float, default=None)

    return parser


def _preview(text: str, limit: int = 160) -> str:
    single = " ".join(text.split())
    return single if len(single) <= limit else single[:limit].rstrip() + "..."


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    effective = replace(
        settings,
        docs_dir=args.docs_dir if args.docs_dir is not None else settings.docs_dir,
        chunk_size=(
            args.chunk_size if args.chunk_size is not None else settings.chunk_size
        ),
        chunk_overlap=(
            args.chunk_overlap
            if args.chunk_overlap is not None
            else settings.chunk_overlap
        ),
    )
    stats = ingest_corpus(effective)
    print(f"Provider       : {effective.provider} (embed={effective.embed_model})")
    print(f"Documents      : {stats.documents_loaded}")
    print(f"Chunks indexed : {stats.chunks_indexed}")
    print(f"Chroma dir     : {stats.index_dir}")
    print(f"BM25 JSON      : {stats.bm25_corpus_path}")
    return 0


def _cmd_inspect_chunks(args: argparse.Namespace, settings: Settings) -> int:
    if args.chunk_size <= 0 or args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        raise ConfigError(
            f"Invalid chunk parameters: chunk_size={args.chunk_size}, overlap={args.chunk_overlap}."
        )
    safe_file = resolve_safe_path(args.file, settings.docs_dir)
    if not safe_file.is_file():
        raise FileNotFoundError(f"Document not found: {args.file}")

    text = safe_file.read_text(encoding="utf-8")
    doc = Document(
        page_content=text,
        metadata={
            "source": safe_file.relative_to(settings.docs_dir.resolve()).as_posix(),
            "stem": safe_file.stem,
            "category": "inspect",
            "ext": safe_file.suffix.lower(),
        },
    )
    naive_chunks = split_documents_naive(
        [doc], chunk_size=args.chunk_size, chunk_overlap=0
    )
    structured_chunks = split_documents_structured(
        [doc], chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
    )

    print(f"File: {args.file} (chunk_size={args.chunk_size}, overlap={args.chunk_overlap})\n")
    print(f"=== NAIVE fixed-character splitting ({len(naive_chunks)} chunks) ===")
    for chunk in naive_chunks:
        print(f"- [{chunk.metadata['chunk_id']}] ({len(chunk.page_content)} chars)")
        print(f"  {_preview(chunk.page_content)}")

    print(f"\n=== STRUCTURED MarkdownHeader + Recursive splitting ({len(structured_chunks)} chunks) ===")
    for chunk in structured_chunks:
        sec = chunk.metadata.get("section_path", "")
        print(
            f"- [{chunk.metadata['chunk_id']}] ({len(chunk.page_content)} chars) | section: {sec}"
        )
        print(f"  {_preview(chunk.page_content)}")
    return 0


def _cmd_retrieve(args: argparse.Namespace, settings: Settings) -> int:
    if args.k <= 0:
        raise ConfigError("--k must be > 0")
    retriever = HybridRetriever(settings)
    chunks = retriever.retrieve(
        query=args.query,
        mode=args.mode,
        k=args.k,
        category=args.category,
        source=args.source,
        min_vector_score=args.min_vector_score,
    )
    print(f"Query : {args.query}")
    print(f"Mode  : {args.mode} | Top-K: {args.k} | Hits: {len(chunks)}")
    if not chunks:
        print("(No matching chunks found.)")
        return 0
    for idx, c in enumerate(chunks, start=1):
        ranks = []
        if c.vector_rank is not None:
            ranks.append(f"vec#{c.vector_rank}")
        if c.bm25_rank is not None:
            ranks.append(f"bm25#{c.bm25_rank}")
        rank_info = f" ({', '.join(ranks)})" if ranks else ""
        print(
            f"\n{idx}. [{c.chunk_id}] score={c.score:.4f}{rank_info} "
            f"| category={c.metadata.get('category')} | section={c.metadata.get('section_path')}"
        )
        print(f"   {_preview(c.content, limit=220)}")
    return 0


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    if args.k <= 0:
        raise ConfigError("--k must be > 0")
    embeddings = build_embeddings(settings)
    llm = build_chat_model(settings)
    retriever = HybridRetriever(settings, embeddings=embeddings)
    result = answer_question(
        question=args.query,
        retriever=retriever,
        llm=llm,
        mode=args.mode,
        k=args.k,
        category=args.category,
        source=args.source,
        min_vector_score=args.min_vector_score,
    )
    print(f"Provider : {settings.provider} (chat={settings.chat_model}, embed={settings.embed_model})")
    print(f"Mode     : {result.mode} | Retrieved: {len(result.retrieved_chunks)} | Refused: {result.refused}")
    if result.refusal_reason:
        print(f"Reason   : {result.refusal_reason}")
    print("\n=== Answer ===")
    print(result.answer)
    print("\n=== Verified Citations ===")
    print(", ".join(f"[{cid}]" for cid in result.citations) if result.citations else "(none)")
    if result.retrieved_chunks:
        print("\n=== Retrieved Evidence ===")
        for c in result.retrieved_chunks:
            print(f"- [{c.chunk_id}] ({c.metadata.get('section_path')}) -> {_preview(c.content, 130)}")
    return 0


def _cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    if args.k <= 0:
        raise ConfigError("--k must be > 0")
    cases = load_eval_cases(args.eval_file)
    retriever = HybridRetriever(settings)
    summaries = run_evaluation(
        cases=cases,
        retriever=retriever,
        k=args.k,
        min_vector_score=args.min_vector_score,
    )
    print(f"Provider : {settings.provider} (embed={settings.embed_model})")
    print(f"Eval set : {args.eval_file} ({sum(1 for c in cases if c.answerable)} answerable / {len(cases)} total)\n")
    print(format_eval_table(summaries))
    if settings.provider == "fake":
        print(
            "\nNote: RAG_PROVIDER=fake uses deterministic token-hashing embeddings (CI/dry-run stub). "
            "Switch to RAG_PROVIDER=ollama or RAG_PROVIDER=openai in .env to observe true semantic vs BM25 vs hybrid lift."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        if args.command == "ingest":
            return _cmd_ingest(args, settings)
        if args.command == "inspect-chunks":
            return _cmd_inspect_chunks(args, settings)
        if args.command == "retrieve":
            return _cmd_retrieve(args, settings)
        if args.command == "ask":
            return _cmd_ask(args, settings)
        if args.command == "eval":
            return _cmd_eval(args, settings)
        parser.error(f"Unknown command: {args.command}")
    except (ConfigError, UnsafePathError, IndexNotFoundError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
