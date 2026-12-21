"""Tests for settings parsing. These need no built dataset."""

import pytest

from pokedex_rag.config import _positive_int_env


def test_default_used_when_unset(monkeypatch):
    monkeypatch.delenv("POKERAG_TEST_INT", raising=False)
    assert _positive_int_env("POKERAG_TEST_INT", 6) == 6


def test_value_read_from_env(monkeypatch):
    monkeypatch.setenv("POKERAG_TEST_INT", " 10 ")
    assert _positive_int_env("POKERAG_TEST_INT", 6) == 10


@pytest.mark.parametrize("raw", ["six", "2.5", ""])
def test_non_integer_gives_clear_error(monkeypatch, raw):
    monkeypatch.setenv("POKERAG_TEST_INT", raw)
    with pytest.raises(ValueError, match="POKERAG_TEST_INT must be a whole number"):
        _positive_int_env("POKERAG_TEST_INT", 6)


@pytest.mark.parametrize("raw", ["0", "-3"])
def test_non_positive_rejected(monkeypatch, raw):
    monkeypatch.setenv("POKERAG_TEST_INT", raw)
    with pytest.raises(ValueError, match="at least 1"):
        _positive_int_env("POKERAG_TEST_INT", 6)


def test_top_k_default_is_positive():
    from pokedex_rag.config import TOP_K
    assert isinstance(TOP_K, int) and TOP_K >= 1


def test_llm_provider_is_lowercased(monkeypatch):
    import importlib

    from pokedex_rag import config
    monkeypatch.setenv("LLM_PROVIDER", "OpenAI")
    try:
        assert importlib.reload(config).LLM_PROVIDER == "openai"
    finally:
        monkeypatch.delenv("LLM_PROVIDER")
        importlib.reload(config)
