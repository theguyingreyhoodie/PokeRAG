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
