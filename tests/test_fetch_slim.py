"""Tests for the functions that trim PokéAPI responses down to what the app stores. No network needed."""

import pytest

pytest.importorskip("httpx")

from pokedex_rag.fetch import slim_generation, slim_type  # noqa: E402


def named(*names):
    return [{"name": n, "url": f"https://pokeapi.co/api/v2/type/{n}"} for n in names]


def test_slim_type_keeps_only_damage_relations_by_name():
    raw = {
        "name": "ground", "id": 5, "moves": ["lots", "of", "noise"],
        "damage_relations": {
            "double_damage_to": named("fire", "electric"),
            "half_damage_to": named("grass"),
            "no_damage_to": named("flying"),
            "double_damage_from": named("water"),
        },
    }
    assert slim_type(raw) == {
        "name": "ground",
        "double_damage_to": ["fire", "electric"],
        "half_damage_to": ["grass"],
        "no_damage_to": ["flying"],
    }


def test_slim_type_handles_empty_relations():
    raw = {"name": "normal", "damage_relations": {"double_damage_to": [], "half_damage_to": named("rock"),
                                                   "no_damage_to": named("ghost")}}
    assert slim_type(raw)["double_damage_to"] == []


def test_slim_generation():
    raw = {"name": "generation-iv", "id": 4, "main_region": {"name": "sinnoh"},
           "version_groups": named("diamond-pearl", "platinum"), "pokemon_species": ["noise"]}
    assert slim_generation(raw) == {"name": "generation-iv", "id": 4, "main_region": "sinnoh",
                                    "version_groups": ["diamond-pearl", "platinum"]}
