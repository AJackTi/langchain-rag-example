import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from langchain_rag.config import ConfigError, Settings, load_settings
from langchain_rag.providers import (
    FakeGroundedChatModel,
    FakeHashEmbeddings,
    build_chat_model,
    build_embeddings,
)


def test_load_settings_defaults_to_fake(monkeypatch, tmp_path):
    for key in [
        "RAG_PROVIDER",
        "RAG_CHAT_MODEL",
        "RAG_EMBED_MODEL",
        "RAG_MIN_VECTOR_SCORE",
        "RAG_CHUNK_SIZE",
        "RAG_CHUNK_OVERLAP",
        "RAG_DOCS_DIR",
        "RAG_INDEX_DIR",
        "OLLAMA_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
    ]:
        monkeypatch.delenv(key, raising=False)
    settings = load_settings(env_file=tmp_path / ".env")
    assert settings.provider == "fake"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 80
    assert settings.min_vector_score is None


def test_load_settings_rejects_invalid_provider(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "unknown")
    with pytest.raises(ConfigError, match="RAG_PROVIDER"):
        load_settings(env_file=tmp_path / ".env")


def test_load_settings_rejects_overlap_ge_chunk_size(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_CHUNK_SIZE", "200")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "200")
    with pytest.raises(ConfigError, match="overlap"):
        load_settings(env_file=tmp_path / ".env")


def test_load_settings_rejects_non_numeric_min_vector_score(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_MIN_VECTOR_SCORE", "not-a-float")
    with pytest.raises(ConfigError, match="RAG_MIN_VECTOR_SCORE"):
        load_settings(env_file=tmp_path / ".env")


@pytest.mark.parametrize("bad_val", ["nan", "NaN", "inf", "-inf"])
def test_load_settings_rejects_nan_and_inf_min_vector_score(monkeypatch, tmp_path, bad_val):
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("RAG_MIN_VECTOR_SCORE", bad_val)
    with pytest.raises(ConfigError, match="RAG_MIN_VECTOR_SCORE"):
        load_settings(env_file=tmp_path / ".env")


def test_load_settings_does_not_mutate_os_environ_and_example_openai_fails_fast(
    monkeypatch, tmp_path
):
    import os
    from pathlib import Path

    monkeypatch.delenv("RAG_CHUNK_SIZE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_PROVIDER=fake\nRAG_CHUNK_SIZE=333\n", encoding="utf-8")
    loaded = load_settings(env_file=env_file)
    assert loaded.chunk_size == 333
    assert "RAG_CHUNK_SIZE" not in os.environ

    # Following README (cp .env.example .env) + switching RAG_PROVIDER=openai must fail fast
    monkeypatch.setenv("RAG_PROVIDER", "openai")
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        load_settings(env_file=Path(".env.example"))


def test_load_settings_requires_openai_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        load_settings(env_file=tmp_path / ".env")


def test_fake_embeddings_are_deterministic_and_unit_length():
    emb = FakeHashEmbeddings(dim=64)
    v1 = emb.embed_query("ERR-4021 token timeout")
    v2 = emb.embed_query("ERR-4021 token timeout")
    assert v1 == v2
    assert len(v1) == 64
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_fake_chat_model_cites_matching_chunk_and_refuses_unrelated():
    llm = FakeGroundedChatModel()
    ctx = "[incident_runbook#0] Ma loi ERR-4021 xay ra khi JWT het han."
    ans = llm.invoke(
        [
            HumanMessage(content=f"<context>\n{ctx}\n</context>\n\nQuestion:\nLoi ERR-4021 la gi?"),
        ]
    )
    assert "[incident_runbook#0]" in ans.content

    refusal = llm.invoke(
        [
            HumanMessage(content=f"<context>\n{ctx}\n</context>\n\nQuestion:\nThoi tiet sao Hoa hom nay the nao?"),
        ]
    )
    assert "không tìm thấy" in refusal.content.lower() or "khong tim thay" in refusal.content.lower()


def test_fake_chat_model_matches_three_segment_codes_and_ignores_markdown_brackets():
    llm = FakeGroundedChatModel()
    ctx = (
        "[architecture#0] (source=architecture.md | section=SVC-AUTH-02)\n"
        "Ma dich vu SVC-AUTH-02 cap phat JWT voi TTL 15 phut.\n"
        "[Docs](https://velacloud.example/auth) va [x] bat buoc RS256."
    )
    ans = llm.invoke(
        [
            HumanMessage(content=f"<context>\n{ctx}\n</context>\n\nQuestion:\nDich vu SVC-AUTH-02 dam nhiem chuc nang gi va TTL cua access token la bao lau?"),
        ]
    )
    assert len(FakeGroundedChatModel._parse_context_blocks(ctx)) == 1
    assert ans.content.rstrip().endswith("[architecture#0]")
    assert "RS256" in ans.content


def test_build_providers_wires_ollama_and_openai_correctly(tmp_path):
    ollama_cfg = Settings(
        provider="ollama",
        chat_model="qwen2.5:3b",
        embed_model="nomic-embed-text",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key=None,
        openai_base_url=None,
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )
    with patch("langchain_rag.providers.ChatOllama") as m_chat, patch(
        "langchain_rag.providers.OllamaEmbeddings"
    ) as m_emb:
        build_chat_model(ollama_cfg)
        build_embeddings(ollama_cfg)
        m_chat.assert_called_once_with(
            model="qwen2.5:3b", base_url="http://127.0.0.1:11434", temperature=0
        )
        m_emb.assert_called_once_with(
            model="nomic-embed-text", base_url="http://127.0.0.1:11434"
        )

    openai_cfg = Settings(
        provider="openai",
        chat_model="gpt-4o-mini",
        embed_model="text-embedding-3-small",
        ollama_base_url="http://127.0.0.1:11434",
        openai_api_key="sk-test-placeholder",
        openai_base_url="https://api.example.com/v1",
        docs_dir=tmp_path,
        index_dir=tmp_path / ".chroma",
    )
    with patch("langchain_rag.providers.ChatOpenAI") as m_chat, patch(
        "langchain_rag.providers.OpenAIEmbeddings"
    ) as m_emb:
        build_chat_model(openai_cfg)
        build_embeddings(openai_cfg)
        m_chat.assert_called_once_with(
            model="gpt-4o-mini",
            api_key="sk-test-placeholder",
            base_url="https://api.example.com/v1",
            temperature=0,
        )
        m_emb.assert_called_once_with(
            model="text-embedding-3-small",
            api_key="sk-test-placeholder",
            base_url="https://api.example.com/v1",
            check_embedding_ctx_length=False,
        )


def _openai_settings(tmp_path, **overrides):
    values = {
        "provider": "openai",
        "chat_model": "chat",
        "embed_model": "embed",
        "ollama_base_url": "http://127.0.0.1:11434",
        "openai_api_key": "chat-key",
        "openai_base_url": None,
        "docs_dir": tmp_path,
        "index_dir": tmp_path / ".chroma",
    }
    return Settings(**{**values, **overrides})


def test_custom_embedding_endpoint_receives_plain_text_and_its_own_key(
    monkeypatch, tmp_path
):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body["input"]))
            reply = json.dumps(
                {
                    "object": "list",
                    "model": "embed",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        settings = _openai_settings(
            tmp_path,
            openai_base_url="https://chat.example.com/v1",
            openai_embed_base_url=f"http://127.0.0.1:{server.server_port}/v1",
            openai_embed_api_key="embed-key",
        )
        vectors = build_embeddings(settings).embed_documents(["hello"])
        server.shutdown()
    assert vectors == [[0.1, 0.2]]
    assert requests == [("/v1/embeddings", "Bearer embed-key", ["hello"])]


def test_separate_embedding_endpoint_requires_its_own_key(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "chat-key")
    monkeypatch.setenv("RAG_EMBED_BASE_URL", "https://embed.example.com/v1")
    monkeypatch.delenv("RAG_EMBED_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="RAG_EMBED_API_KEY"):
        load_settings(env_file=tmp_path / ".env.missing")
