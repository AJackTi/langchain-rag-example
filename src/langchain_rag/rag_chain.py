"""Modern LangChain v1 LCEL RAG chain with strict grounding and inline citations."""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from langchain_rag.config import REFUSAL_MESSAGE
from langchain_rag.retrieval import HybridRetriever, RetrievalMode, RetrievedChunk

_CITATION_PATTERN = re.compile(r"\[([^\[\]\s]+)\]")

SYSTEM_PROMPT_TEMPLATE = (
    "Bạn là trợ lý kỹ thuật trả lời câu hỏi dựa HOÀN TOÀN vào ngữ cảnh (Context) được cung cấp bên dưới.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có thật trong các đoạn Context; tuyệt đối không bịa thêm số liệu, mã lỗi hoặc URL.\n"
    "2. Mỗi ý quan trọng phải kèm trích dẫn nguồn đúng định dạng [chunk_id] (ví dụ: [incident_runbook#0]).\n"
    "3. Nếu Context không đủ thông tin để trả lời câu hỏi, hãy trả lời nguyên văn câu sau:\n"
    f"\"{REFUSAL_MESSAGE}\"\n\n"
    "Context:\n"
    "{context}"
)


@dataclass(frozen=True)
class RAGAnswer:
    """Structured result from the end-to-end RAG pipeline."""

    question: str
    answer: str
    citations: list[str]
    retrieved_chunks: list[RetrievedChunk]
    mode: RetrievalMode
    refused: bool


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as labeled `[chunk_id]` evidence blocks for the LLM."""
    blocks: list[str] = []
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        section = chunk.metadata.get("section_path", "")
        header = f"[{chunk.chunk_id}] (source={source}"
        if section:
            header += f" | section={section}"
        header += ")"
        blocks.append(f"{header}\n{chunk.content.strip()}")
    return "\n\n".join(blocks)


def extract_citations(text: str, valid_chunk_ids: set[str]) -> list[str]:
    """Extract unique valid `[chunk_id]` citations in order of first appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_PATTERN.finditer(text):
        cid = match.group(1)
        if cid in valid_chunk_ids and cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def build_rag_chain(llm: BaseChatModel) -> Runnable:
    """Build a pure LangChain v1 LCEL prompt -> model -> string parser chain."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT_TEMPLATE),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def answer_question(
    question: str,
    retriever: HybridRetriever,
    llm: BaseChatModel,
    mode: RetrievalMode = "hybrid",
    k: int = 4,
    category: str | None = None,
    source: str | None = None,
    min_vector_score: float | None = None,
) -> RAGAnswer:
    """Run retrieve -> ground -> generate with empty-retrieval short-circuit refusal."""
    chunks = retriever.retrieve(
        query=question,
        mode=mode,
        k=k,
        category=category,
        source=source,
        min_vector_score=min_vector_score,
    )

    if not chunks:
        return RAGAnswer(
            question=question,
            answer=REFUSAL_MESSAGE,
            citations=[],
            retrieved_chunks=[],
            mode=mode,
            refused=True,
        )

    context = format_context(chunks)
    chain = build_rag_chain(llm)
    raw_answer = str(chain.invoke({"context": context, "question": question})).strip()

    valid_ids = {c.chunk_id for c in chunks}
    citations = extract_citations(raw_answer, valid_ids)
    lowered = raw_answer.lower()
    refused = (REFUSAL_MESSAGE in raw_answer) or (
        not citations
        and (
            "không tìm thấy" in lowered
            or "khong tim thay" in lowered
            or "i don't know" in lowered
        )
    )

    return RAGAnswer(
        question=question,
        answer=raw_answer,
        citations=citations,
        retrieved_chunks=chunks,
        mode=mode,
        refused=refused,
    )
