"""Tests for picking up Pokémon from chat history. Uses a stand-in Pokédex, so no built dataset is needed."""

import pytest

pytest.importorskip("chromadb")
pytest.importorskip("httpx")

from pokedex_rag import rag  # noqa: E402


class FakeDex:
    NAMES = {"garchomp", "gengar", "pikachu"}

    def find_in_text(self, text):
        return [(w, i) for i, w in enumerate(text.lower().replace("?", "").split()) if w in self.NAMES]


@pytest.fixture(autouse=True)
def fake_dex(monkeypatch):
    monkeypatch.setattr(rag, "get_pokedex", lambda: FakeDex())


def test_uses_most_recent_user_message_with_names():
    history = [
        {"role": "user", "content": "Tell me about Pikachu"},
        {"role": "assistant", "content": "Garchomp is not Pikachu..."},
        {"role": "user", "content": "How do I beat Gengar?"},
        {"role": "user", "content": "and its weaknesses?"},
    ]
    assert rag.history_pokemon(history) == ["gengar"]


def test_ignores_assistant_messages():
    assert rag.history_pokemon([{"role": "assistant", "content": "Garchomp"}]) is None


def test_empty_history():
    assert rag.history_pokemon(None) is None
    assert rag.history_pokemon([]) is None


def test_malformed_messages_are_skipped():
    history = [
        {"role": "user", "content": "garchomp"},
        {"role": "user", "content": None},
        {"role": "user"},
        "not a message",
    ]
    assert rag.history_pokemon(history) == ["garchomp"]
