"""Tests for the keyword patterns the router uses to spot intent. These need no built dataset."""

import pytest

from pokedex_rag.router import COMPARE, COMPARE_WEAK, COUNTER, EVOLVE, MY_TEAM, TEAM
from pokedex_rag.store import norm


def low(text):
    return f" {norm(text)} "


@pytest.mark.parametrize("pattern,text", [
    (COUNTER, "How do I counter Garchomp?"),
    (COUNTER, "What beats Gengar"),
    (COUNTER, "I keep losing to Dragapult"),
    (TEAM, "Build me a team around Garchomp"),
    (TEAM, "rate my team"),
    (MY_TEAM, "My team is Charizard and Pikachu"),
    (COMPARE, "Garchomp vs Salamence"),
    (COMPARE_WEAK, "Is Dragapult faster than Garchomp?"),
    (EVOLVE, "What level does Gible evolve?"),
])
def test_keyword_found(pattern, text):
    assert pattern.search(low(text))


@pytest.mark.parametrize("pattern,text", [
    (COUNTER, "Tell me about Garchomp"),
    (COMPARE, "Is Garchomp good?"),
    (EVOLVE, "What type is Gible?"),
    (MY_TEAM, "Build a team around Garchomp"),
])
def test_keyword_absent(pattern, text):
    assert not pattern.search(low(text))
