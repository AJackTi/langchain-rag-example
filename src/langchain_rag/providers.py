"""LLM and Embedding providers (fake offline stub, Ollama local, OpenAI-compatible)."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_rag.config import REFUSAL_MESSAGE, Settings

_TOKEN_PATTERN = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_CODE_PATTERN = re.compile(
    r"^[a-z]{2,6}(?:[-.][a-z0-9]+)*[-.]\d[\w.-]*$", re.IGNORECASE
)
_CHUNK_HEADER_PATTERN = re.compile(r"^\[([^\[\]\s]+#[^\[\]\s]+)\]\s*(.*)$")

_STOPWORDS = frozenset(
    {
        # Vietnamese common question/function words
        "là", "gì", "của", "và", "các", "cho", "trong", "khi", "có", "không",
        "được", "với", "từ", "đến", "về", "như", "thế", "nào", "bao", "nhiêu",
        "mấy", "ở", "đâu", "thì", "một", "những", "này", "đó", "để", "hay",
        "hoặc", "tại", "sao", "ra", "những", "bị", "do", "sau", "trước", "vào",
        "la", "gi", "cua", "va", "cac", "co", "khong", "duoc", "voi", "nhu",
        "the", "nao", "bao", "nhieu", "may", "o", "dau", "thi", "mot", "nay",
        "de", "tai", "hom", "nay",
        # English common stopwords
        "the", "is", "are", "was", "were", "what", "how", "when", "where",
        "why", "who", "which", "and", "for", "with", "from", "that", "this",
        "can", "does", "do", "did", "to", "of", "in", "on", "at", "by", "an", "a",
    }
)


def _tokenize_text(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(unicodedata.normalize("NFC", text))]


def _meaningful_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _tokenize_text(text)
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


class FakeHashEmbeddings(Embeddings):
    """Deterministic local token-hashing embeddings for zero-setup dry-runs & CI.

    Strictly a mechanical stub: projects hashed tokens into a fixed-size vector
    and L2-normalizes it. It does NOT capture true semantic synonyms — switch
    to `ollama` or `openai` to evaluate genuine semantic retrieval.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _tokenize_text(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class FakeGroundedChatModel(BaseChatModel):
    """Deterministic offline chat model stub for testing grounded RAG chains.

    Parses `[chunk_id]` evidence blocks from the `<context>` section, picks blocks
    with meaningful token overlap against the user's question, and responds
    with extracted snippets + inline `[chunk_id]` citations (or REFUSAL_MESSAGE).
    """

    @property
    def _llm_type(self) -> str:
        return "fake-grounded"

    @staticmethod
    def _parse_context_blocks(context: str) -> list[tuple[str, str]]:
        blocks: list[tuple[str, list[str]]] = []
        current_id: str | None = None
        current_lines: list[str] = []

        for raw_line in context.splitlines():
            line = raw_line.strip()
            match = _CHUNK_HEADER_PATTERN.match(line)
            if match:
                if current_id is not None:
                    blocks.append((current_id, current_lines))
                current_id = match.group(1).strip()
                remainder = match.group(2).strip()
                # Ignore structured metadata headers like "(source=... | section=...)"
                if remainder and not (
                    remainder.startswith("(source=") and remainder.endswith(")")
                ):
                    current_lines = [remainder]
                else:
                    current_lines = []
            elif current_id is not None and line:
                current_lines.append(line)

        if current_id is not None:
            blocks.append((current_id, current_lines))

        return [(cid, " ".join(lines).strip()) for cid, lines in blocks if lines]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        human_text = next(
            (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)),
            "",
        )
        context, _, question = human_text.partition("</context>")
        q_tokens = _meaningful_tokens(question.strip().removeprefix("Question:"))
        q_codes = {t for t in q_tokens if _CODE_PATTERN.match(t)}
        blocks = self._parse_context_blocks(context)

        if not q_tokens or not blocks:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=REFUSAL_MESSAGE))]
            )

        scored: list[tuple[float, str, str]] = []
        for chunk_id, text in blocks:
            b_tokens = _meaningful_tokens(text)
            overlap = q_tokens & b_tokens
            if not overlap:
                continue
            code_hit = bool(q_codes & overlap)
            ratio = len(overlap) / max(len(q_tokens), 1)
            if code_hit or (len(overlap) >= 2 and ratio >= 0.50) or (
                len(q_tokens) <= 2 and len(overlap) >= 1
            ):
                score = len(overlap) + (5.0 if code_hit else 0.0) + ratio
                scored.append((score, chunk_id, text))

        if not scored:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=REFUSAL_MESSAGE))]
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        top_blocks = scored[:2]
        answer_lines = ["Dựa trên tài liệu truy xuất được (chế độ fake stub):"]
        for _, chunk_id, text in top_blocks:
            snippet = text[:280].rstrip()
            if len(text) > 280:
                snippet += "..."
            answer_lines.append(f"- {snippet} [{chunk_id}]")

        content = "\n".join(answer_lines)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))]
        )


def build_embeddings(settings: Settings) -> Embeddings:
    """Create the LangChain Embeddings instance for the configured provider."""
    if settings.provider == "fake":
        return FakeHashEmbeddings()
    if settings.provider == "ollama":
        return OllamaEmbeddings(
            model=settings.embed_model,
            base_url=settings.ollama_base_url,
        )
    if settings.provider == "openai":
        base_url = settings.openai_embed_base_url or settings.openai_base_url
        return OpenAIEmbeddings(
            model=settings.embed_model,
            api_key=settings.openai_embed_api_key or settings.openai_api_key,
            base_url=base_url,
            # By default LangChain posts token-ID arrays, an OpenAI-specific input format.
            # Custom endpoints get plain text instead.
            check_embedding_ctx_length=base_url is None,
        )
    raise ValueError(f"Unsupported provider: {settings.provider}")


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Create the LangChain BaseChatModel instance for the configured provider."""
    if settings.provider == "fake":
        return FakeGroundedChatModel()
    if settings.provider == "ollama":
        return ChatOllama(
            model=settings.chat_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
    if settings.provider == "openai":
        return ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            temperature=0,
        )
    raise ValueError(f"Unsupported provider: {settings.provider}")
