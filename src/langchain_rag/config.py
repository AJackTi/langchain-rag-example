"""Configuration loading and validation for langchain-rag-example."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ProviderName = Literal["fake", "ollama", "openai"]

REFUSAL_MESSAGE = (
    "Tôi không tìm thấy đủ thông tin trong tài liệu hiện có để trả lời câu hỏi này."
)

_DEFAULT_MODELS: dict[ProviderName, tuple[str, str]] = {
    "fake": ("fake-grounded", "fake-hash-128"),
    "ollama": ("qwen2.5:3b", "nomic-embed-text"),
    "openai": ("gpt-4o-mini", "text-embedding-3-small"),
}

_VALID_PROVIDERS: set[str] = set(_DEFAULT_MODELS.keys())


class ConfigError(ValueError):
    """Raised when environment or runtime RAG configuration is invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the RAG pipeline."""

    provider: ProviderName
    chat_model: str
    embed_model: str
    ollama_base_url: str
    openai_api_key: str | None
    openai_base_url: str | None
    docs_dir: Path
    index_dir: Path
    chunk_size: int = 500
    chunk_overlap: int = 80
    min_vector_score: float | None = None

    def __post_init__(self) -> None:
        if self.provider not in _VALID_PROVIDERS:
            raise ConfigError(
                f"Invalid RAG_PROVIDER={self.provider!r}. "
                f"Expected one of: {', '.join(sorted(_VALID_PROVIDERS))}."
            )
        if self.chunk_size <= 0:
            raise ConfigError(
                f"Invalid RAG_CHUNK_SIZE={self.chunk_size}. Must be > 0."
            )
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ConfigError(
                f"Invalid chunk overlap ({self.chunk_overlap}): "
                f"must satisfy 0 <= overlap < chunk_size ({self.chunk_size})."
            )
        if self.provider == "openai" and not (
            self.openai_api_key and self.openai_api_key.strip()
        ):
            raise ConfigError(
                "OPENAI_API_KEY is required when RAG_PROVIDER=openai. "
                "Set it in your environment or .env file."
            )


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {name}={raw!r}.") from exc


def _parse_optional_float_env(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {name}={raw!r}.") from exc


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from optional `.env` file and process environment variables.

    Existing process environment variables always take precedence over `.env`.
    """
    target_env = env_file if env_file is not None else Path(".env")
    if target_env.is_file():
        load_dotenv(dotenv_path=target_env, override=False)

    raw_provider = os.getenv("RAG_PROVIDER", "fake").strip().lower() or "fake"
    if raw_provider not in _VALID_PROVIDERS:
        raise ConfigError(
            f"Invalid RAG_PROVIDER={raw_provider!r}. "
            f"Expected one of: {', '.join(sorted(_VALID_PROVIDERS))}."
        )
    provider: ProviderName = raw_provider  # type: ignore[assignment]

    default_chat, default_embed = _DEFAULT_MODELS[provider]
    chat_model = os.getenv("RAG_CHAT_MODEL", "").strip() or default_chat
    embed_model = os.getenv("RAG_EMBED_MODEL", "").strip() or default_embed
    ollama_base_url = (
        os.getenv("OLLAMA_BASE_URL", "").strip() or "http://127.0.0.1:11434"
    )
    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip() or None
    openai_base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    docs_dir = Path(os.getenv("RAG_DOCS_DIR", "").strip() or "data/docs")
    index_dir = Path(os.getenv("RAG_INDEX_DIR", "").strip() or ".chroma")
    chunk_size = _parse_int_env("RAG_CHUNK_SIZE", 500)
    chunk_overlap = _parse_int_env("RAG_CHUNK_OVERLAP", 80)
    min_vector_score = _parse_optional_float_env("RAG_MIN_VECTOR_SCORE")

    return Settings(
        provider=provider,
        chat_model=chat_model,
        embed_model=embed_model,
        ollama_base_url=ollama_base_url,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        docs_dir=docs_dir,
        index_dir=index_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_vector_score=min_vector_score,
    )
