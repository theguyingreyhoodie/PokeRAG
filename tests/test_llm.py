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
