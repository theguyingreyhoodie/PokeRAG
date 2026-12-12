"""Tests for LLM provider selection. No network or API keys needed."""

import pytest

pytest.importorskip("httpx")

from pokedex_rag import config, llm  # noqa: E402


def test_describe_reports_provider_and_model(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "llama3.2:3b")
    assert llm.describe() == {"provider": "ollama", "model": "llama3.2:3b"}


def test_describe_none_provider_has_no_model(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "none")
    assert llm.describe() == {"provider": "none", "model": None}


def test_unknown_provider_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "none")
    with pytest.raises(llm.LLMError, match="Unknown or disabled LLM_PROVIDER 'none'"):
        llm.stream("system", [])


def test_stream_dispatches_to_selected_provider(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setitem(llm.PROVIDERS, "ollama", lambda system, messages: iter([system, *[m["content"] for m in messages]]))
    assert list(llm.stream("sys", [{"role": "user", "content": "hi"}])) == ["sys", "hi"]


def test_openai_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    with pytest.raises(llm.LLMError, match="OPENAI_API_KEY is not set"):
        next(llm.stream_openai("system", []))


# ---------- HTTP backends, with fake responses ----------

import httpx  # noqa: E402


class FakeResponse:
    def __init__(self, status=200, lines=()):
        self.status_code, self._lines = status, list(lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self):
        return iter(self._lines)

    def read(self):
        return b"nope"


def patch_stream(monkeypatch, result):
    def fake(*args, **kwargs):
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(llm.httpx, "stream", fake)


def test_openai_streams_text_chunks(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "k")
    patch_stream(monkeypatch, FakeResponse(lines=[
        'data: {"choices":[{"delta":{"content":"Gar"}}]}',
        'data: {"choices":[{"delta":{}}]}',
        'data: {"choices":[]}',
        'data: {"choices":[{"delta":{"content":"chomp"}}]}',
        "data: [DONE]",
    ]))
    assert "".join(llm.stream_openai("s", [])) == "Garchomp"


def test_openai_connection_error_is_clear(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "k")
    patch_stream(monkeypatch, httpx.ConnectError("boom"))
    with pytest.raises(llm.LLMError, match="Can't reach the LLM API"):
        list(llm.stream_openai("s", []))


def test_openai_timeout_is_clear(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "k")
    patch_stream(monkeypatch, httpx.ReadTimeout("slow"))
    with pytest.raises(llm.LLMError, match="too long"):
        list(llm.stream_openai("s", []))


def test_ollama_timeout_is_clear(monkeypatch):
    patch_stream(monkeypatch, httpx.ReadTimeout("slow"))
    with pytest.raises(llm.LLMError, match="Ollama took too long"):
        list(llm.stream_ollama("s", []))


def test_non_200_is_reported(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "k")
    patch_stream(monkeypatch, FakeResponse(status=429))
    with pytest.raises(llm.LLMError, match="returned 429"):
        list(llm.stream_openai("s", []))
