"""Tests for reading a generation out of a question. These need no built dataset."""

import pytest

from pokedex_rag.router import gen_region
from pokedex_rag.store import norm


def region(text):
    return gen_region(f" {norm(text)} ")


@pytest.mark.parametrize("text,expected", [
    ("best gen 4 pokemon", "sinnoh"),
    ("gen4 starters", "sinnoh"),
    ("Generation IV water types", "sinnoh"),
    ("gen ix legendaries", "paldea"),
    ("generation 1 fire types", "kanto"),
    ("4th gen pokemon", "sinnoh"),
    ("2nd generation", "johto"),
    ("fifth generation dragons", "unova"),
    ("generation four", "sinnoh"),
    ("gen nine", "paldea"),
])
def test_generation_phrases(text, expected):
    assert region(text) == expected


@pytest.mark.parametrize("text", ["fastest pokemon", "gen 0", "my 4th pokemon", "the first one"])
def test_no_generation(text):
    assert region(text) is None


# ---------- regions ----------

from pokedex_rag.router import mentioned_region  # noqa: E402


@pytest.mark.parametrize("text,expected", [
    ("best Kanto starters", "kanto"),
    ("Alolan forms", "alola"),
    ("Paldean water types", "paldea"),
    ("Hisuian Pokemon", "hisui"),
    ("Galarian forms", "galar"),
    ("Kalosian dragons", "kalos"),
    ("Unovan legendaries", "unova"),
])
def test_region_words(text, expected):
    assert mentioned_region(f" {norm(text)} ") == expected


def test_no_region():
    assert mentioned_region(" fastest water types ") is None


def test_region_listed_first_wins():
    # REGIONS order decides when a question names two regions.
    assert mentioned_region(f" {norm('Kanto vs Johto starters')} ") == "kanto"


def test_region_inside_another_word_is_ignored():
    assert mentioned_region(" kantoese ") is None
