"""Quantitative retrieval evaluator comparing vector, BM25, and hybrid RRF."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from langchain_rag.retrieval import HybridRetriever, RetrievalMode

EVAL_MODES: tuple[RetrievalMode, ...] = ("vector", "bm25", "hybrid")


@dataclass(frozen=True)
class EvalCase:
    """Single golden benchmark question for retrieval evaluation."""

    id: str
    question: str
    expected_source: str
    expected_substring: str
    category_filter: str | None
    query_type: str
    answerable: bool


@dataclass(frozen=True)
class ModeEvalSummary:
    """Aggregate Hit@K and MRR metrics for one retrieval mode."""

    mode: RetrievalMode
    k: int
    total: int
    hits: int
    hit_rate: float
    mrr: float
    missed_ids: list[str]


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load golden evaluation questions from UTF-8 JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Evaluation dataset must be a JSON list: {path}")

    cases: list[EvalCase] = []
    for item in raw:
        cases.append(
            EvalCase(
                id=str(item["id"]),
                question=str(item["question"]),
                expected_source=str(item.get("expected_source", "")),
                expected_substring=str(item.get("expected_substring", "")),
                category_filter=item.get("category_filter"),
                query_type=str(item.get("query_type", "general")),
                answerable=bool(item.get("answerable", True)),
            )
        )
    return cases


def evaluate_mode(
    cases: list[EvalCase],
    retriever: HybridRetriever,
    mode: RetrievalMode,
    k: int = 3,
    min_vector_score: float | None = None,
) -> ModeEvalSummary:
    """Compute Hit@K and MRR on all answerable cases for a single retrieval mode."""
    answerable_cases = [c for c in cases if c.answerable]
    total = len(answerable_cases)
    if total == 0:
        return ModeEvalSummary(
            mode=mode, k=k, total=0, hits=0, hit_rate=0.0, mrr=0.0, missed_ids=[]
        )

    hits = 0
    rr_sum = 0.0
    missed_ids: list[str] = []

    for case in answerable_cases:
        results = retriever.retrieve(
            query=case.question,
            mode=mode,
            k=k,
            category=case.category_filter,
            min_vector_score=min_vector_score,
        )
        expected_sub = case.expected_substring.lower()
        hit_rank: int | None = None
        for rank, chunk in enumerate(results, start=1):
            source_ok = (
                not case.expected_source
                or chunk.metadata.get("source") == case.expected_source
            )
            text_ok = not expected_sub or (expected_sub in chunk.content.lower())
            if source_ok and text_ok:
                hit_rank = rank
                break

        if hit_rank is not None:
            hits += 1
            rr_sum += 1.0 / hit_rank
        else:
            missed_ids.append(case.id)

    return ModeEvalSummary(
        mode=mode,
        k=k,
        total=total,
        hits=hits,
        hit_rate=hits / total,
        mrr=rr_sum / total,
        missed_ids=missed_ids,
    )


def run_evaluation(
    cases: list[EvalCase],
    retriever: HybridRetriever,
    k: int = 3,
    min_vector_score: float | None = None,
) -> list[ModeEvalSummary]:
    """Run retrieval evaluation across vector, bm25, and hybrid modes."""
    return [
        evaluate_mode(
            cases=cases,
            retriever=retriever,
            mode=mode,
            k=k,
            min_vector_score=min_vector_score,
        )
        for mode in EVAL_MODES
    ]


def format_eval_table(summaries: list[ModeEvalSummary]) -> str:
    """Format side-by-side retrieval metrics as a clean Markdown table."""
    lines = [
        "| Mode   | Top-K | Hits  | Hit@K  | MRR    | Missed |",
        "|--------|------:|------:|-------:|-------:|--------|",
    ]
    for s in summaries:
        missed = ", ".join(s.missed_ids) if s.missed_ids else "-"
        lines.append(
            f"| {s.mode:<6} | {s.k:>5} | {s.hits:>2}/{s.total:<2} | "
            f"{s.hit_rate:>6.2%} | {s.mrr:>6.3f} | {missed} |"
        )
    return "\n".join(lines)
