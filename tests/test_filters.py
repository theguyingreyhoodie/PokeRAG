"""Tests for numeric filter parsing ("under 50 kg", "speed of at least 100"). These need no built dataset."""

import pytest

from pokedex_rag.router import Query, parse_filters


class EmptyDex:
    """parse_filters only looks up moves and abilities; none are needed for numeric conditions."""
    moves = {}
    abilities = {}


def numeric(text):
    q = Query(text=text)
    low = f" {text.lower()} "
    parse_filters(EmptyDex(), q, text, low)
    return q.numeric


@pytest.mark.parametrize("text,cond", [
    ("Pokemon no more than 50 kg", ("weight_kg", "<=", 50)),
    ("Pokemon not more than 2 m tall", ("height_m", "<=", 2)),
    ("Pokemon no less than 100 kg", ("weight_kg", ">=", 100)),
    ("Pokemon with speed no more than 30", ("spe", "<=", 30)),
    ("Pokemon with no less than 120 attack", ("atk", ">=", 120)),
    ("Pokemon fewer than 10 kg", ("weight_kg", "<", 10)),
])
def test_negated_comparisons(text, cond):
    assert numeric(text) == [cond]


@pytest.mark.parametrize("text,cond", [
    ("Ground types under 50 kg", ("weight_kg", "<", 50)),
    ("Pokemon more than 200 kg", ("weight_kg", ">", 200)),
    ("Pokemon under 20 lbs", ("weight_kg", "<", 9.07)),
    ("Which Pokémon have Sp. Atk above 140?", ("spa", ">", 140)),
    ("Pokemon with at least 130 attack", ("atk", ">=", 130)),
])
def test_plain_comparisons_unchanged(text, cond):
    assert numeric(text) == [cond]


def test_no_numbers_no_conditions():
    assert numeric("fastest water types") == []


@pytest.mark.parametrize("text,cond", [
    ("Pokemon under 150 cm", ("height_m", "<", 1.5)),
    ("Pokemon over 100 kilogram", ("weight_kg", ">", 100)),
    ("Pokemon under 1 meter", ("height_m", "<", 1)),
    ("Pokemon under 2 metre", ("height_m", "<", 2)),
    ("Pokemon taller than 6 inches", ("height_m", ">", 0.15)),
    ("Pokemon lighter than 1 pound", ("weight_kg", "<", 0.45)),
    ("Pokemon under 50kg", ("weight_kg", "<", 50)),
])
def test_unit_spellings(text, cond):
    assert numeric(text) == [cond]


def test_two_conditions_in_one_question():
    assert numeric("Pokemon under 50 kg with speed over 100") == [("weight_kg", "<", 50), ("spe", ">", 100)]


def test_decimal_sizes():
    assert numeric("Pokemon under 1.5 m") == [("height_m", "<", 1.5)]
