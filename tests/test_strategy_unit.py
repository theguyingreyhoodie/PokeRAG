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


# ---------- matchups on a tiny type chart ----------

from pokedex_rag.strategy import matchup, offense, threat  # noqa: E402
from pokedex_rag.typechart import TypeChart  # noqa: E402


class TinyDex:
    chart = TypeChart({
        "water": {"double_damage_to": ["fire", "ground"], "half_damage_to": ["water", "grass"], "no_damage_to": []},
        "fire": {"double_damage_to": ["grass"], "half_damage_to": ["water", "fire"], "no_damage_to": []},
        "grass": {"double_damage_to": ["water", "ground"], "half_damage_to": ["fire", "grass"], "no_damage_to": []},
        "ground": {"double_damage_to": ["fire"], "half_damage_to": ["grass"], "no_damage_to": []},
    })


def fighter(name, types, spe=80, best_moves=None):
    return {"display": name, "types": types, "abilities": [{"name": "none", "hidden": False}],
            "best_moves": best_moves or {}, "stats": {"hp": 80, "atk": 100, "def": 80, "spa": 60, "spd": 80, "spe": spe}}


def test_speed_tie_is_not_called_slower():
    a, b = fighter("A", ["water"], spe=90), fighter("B", ["fire"], spe=90)
    assert "speed tie" in matchup(TinyDex, a, b)["reason"]
    assert "slower" not in matchup(TinyDex, a, b)["reason"]


def test_speed_comparison_wording():
    fast, slow = fighter("Fast", ["water"], spe=100), fighter("Slow", ["fire"], spe=50)
    assert "outspeeds it" in matchup(TinyDex, fast, slow)["reason"]
    assert "slower than it" in matchup(TinyDex, slow, fast)["reason"]
