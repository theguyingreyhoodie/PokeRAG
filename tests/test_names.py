"""Tests for name normalisation. These need no built dataset."""

import pytest

from pokedex_rag.store import norm


@pytest.mark.parametrize("text,expected", [
    ("Nidoran♀", "nidoran f"),
    ("Nidoran♂", "nidoran m"),
    ("nidoran-f", "nidoran f"),
    ("Farfetch’d", "farfetchd"),
    ("Mr. Mime", "mr mime"),
    ("Flabébé", "flabebe"),
    ("Type: Null", "type null"),
    ("Ho-Oh", "ho oh"),
    ("  PIKACHU!! ", "pikachu"),
])
def test_norm(text, expected):
    assert norm(text) == expected


def test_gendered_nidoran_forms_stay_distinct():
    assert norm("Nidoran♀") != norm("Nidoran♂")
    assert norm("Nidoran♀") == norm("nidoran-f")


# ---------- move/ability mentions ----------

from pokedex_rag.store import mentioned_names, pretty  # noqa: E402

TABLE = {
    "earthquake": {"display": "Earthquake"},
    "u-turn": {"display": "U-turn"},
    "counter": {"display": "Counter"},     # everyday word, on the stoplist
    "go": {"display": "Go"},               # two letters: too short to count as a mention
}


def mentions(text):
    return mentioned_names(TABLE, f" {norm(text)} ")


def test_finds_named_moves():
    assert mentions("Which Pokémon learn Earthquake and U-turn?") == ["earthquake", "u-turn"]


def test_stoplist_and_short_names_ignored():
    assert mentions("go and counter it") == []


def test_partial_words_do_not_match():
    assert mentions("earthquakes are scary") == []


def test_pretty():
    assert pretty("u-turn") == "U Turn"
    assert pretty("charizard-mega-x") == "Charizard Mega X"


@pytest.mark.parametrize("text,expected", [
    ("Porygon-Z", "porygon z"),
    ("Mime Jr.", "mime jr"),
    ("Sirfetch’d", "sirfetchd"),
    ("Kommo-o", "kommo o"),
])
def test_norm_more_punctuated_names(text, expected):
    assert norm(text) == expected


def test_norm_empty_string():
    assert norm("") == ""


def test_norm_is_idempotent():
    for s in ["Nidoran♀", "Mr. Mime", "Flabébé"]:
        assert norm(norm(s)) == norm(s)
