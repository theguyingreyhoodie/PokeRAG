"""Unit tests for battle math on hand-made Pokémon records. These need no built dataset."""

from pokedex_rag.strategy import crippled


def mon(abilities):
    return {"abilities": [{"name": a, "hidden": False} for a in abilities]}


def test_crippled_when_every_ability_is_crippling():
    assert crippled(mon(["truant"]))  # Slaking
    assert crippled(mon(["slow-start"]))  # Regigigas


def test_not_crippled_with_a_normal_option():
    assert not crippled(mon(["truant", "vital-spirit"]))


def test_missing_ability_data_is_not_crippling():
    assert not crippled(mon([]))
    assert not crippled({})
