from pathlib import Path
from unittest.mock import MagicMock

from langchain_rag.cli import main
from langchain_rag.eval import (
    EvalCase,
    evaluate_mode,
    format_eval_table,
    load_eval_cases,
)
from langchain_rag.retrieval import RetrievedChunk


def test_eval_questions_file_is_valid_and_has_answerable_and_unanswerable():
    cases = load_eval_cases(Path("data/eval_questions.json"))
    assert len(cases) >= 8
    assert any(c.answerable for c in cases)
    assert any(not c.answerable for c in cases)


def test_eval_q08_substring_uniquely_matches_vat_invoice_section():
    from langchain_rag.ingest import load_documents, split_documents_structured

    cases = {c.id: c for c in load_eval_cases(Path("data/eval_questions.json"))}
    q08 = cases["q08"]
    docs = [d for d in load_documents(Path("data/docs")) if d.metadata["source"] == "billing_policy.md"]
    chunks = split_documents_structured(docs, chunk_size=500, chunk_overlap=80)
    matched = [c for c in chunks if q08.expected_substring.lower() in c.page_content.lower()]
    assert len(matched) == 1
    assert "VAT" in matched[0].metadata["section_path"]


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
    for key in [
        "RAG_CHAT_MODEL",
        "RAG_EMBED_MODEL",
        "RAG_DOCS_DIR",
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "RAG_MIN_VECTOR_SCORE",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))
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
