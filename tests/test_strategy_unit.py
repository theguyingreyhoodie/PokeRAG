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


def test_offense_adds_stab_bonus():
    # Water STAB on Fire: 2x effectiveness * 1.5 STAB.
    mult, move, mtype, eff = offense(TinyDex, fighter("A", ["water"], best_moves={"water": "surf"}), fighter("B", ["fire"]))
    assert (mult, move, mtype, eff) == (3.0, "surf", "water", 2.0)


def test_offense_prefers_super_effective_coverage_over_resisted_stab():
    attacker = fighter("A", ["fire"], best_moves={"fire": "flamethrower", "ground": "earthquake"})
    mult, move, mtype, _ = offense(TinyDex, attacker, fighter("B", ["water"]))
    # Resisted Fire STAB is 0.5 * 1.5 = 0.75; neutral Ground coverage is 1.0, so coverage wins.
    assert (mult, move, mtype) == (1.0, "earthquake", "ground")


def test_offense_falls_back_to_own_types_without_moves():
    mult, move, mtype, _ = offense(TinyDex, fighter("A", ["grass"]), fighter("B", ["ground"]))
    assert (mult, move, mtype) == (3.0, None, "grass")


def test_threat_weights_coverage_at_two_thirds():
    attacker = fighter("A", ["fire"], best_moves={"fire": "flamethrower", "water": "hydro-pump"})
    weighted, stab, stab_t, cov, cov_m = threat(TinyDex, attacker, fighter("B", ["ground"]))
    assert (stab, stab_t, cov, cov_m) == (1.0, "fire", 2.0, "hydro-pump")
    assert weighted == 2.0 * 2 / 3


def test_threat_uses_stab_when_it_is_stronger():
    attacker = fighter("A", ["water"], best_moves={"water": "surf", "grass": "giga-drain"})
    weighted, stab, *_ = threat(TinyDex, attacker, fighter("B", ["fire"]))
    assert weighted == stab == 2.0
