"""Unit tests for ability-based type modifiers. These need no built dataset."""

from pokedex_rag.typechart import ability_mods


def ab(name, hidden=False):
    return {"name": name, "hidden": hidden}


def test_single_ability_gives_immunity():
    # Rotom-Wash only has Levitate, so it is always Ground-immune.
    assert ability_mods([ab("levitate")])["ground"] == (0, "levitate")


def test_mixed_abilities_give_no_guarantee():
    # Bronzong can have Levitate or Heatproof, so neither modifier is guaranteed.
    mods = ability_mods([ab("levitate"), ab("heatproof")])
    assert "ground" not in mods
    assert "fire" not in mods


def test_hidden_ability_ignored_when_regular_ones_exist():
    mods = ability_mods([ab("overgrow"), ab("sap-sipper", hidden=True)])
    assert "grass" not in mods


def test_hidden_ability_used_when_it_is_the_only_option():
    assert ability_mods([ab("flash-fire", hidden=True)])["fire"] == (0, "flash-fire")


def test_ability_with_several_modifiers():
    mods = ability_mods([ab("dry-skin")])
    assert mods["water"] == (0, "dry-skin")
    assert mods["fire"] == (1.25, "dry-skin")


def test_no_modifiers_for_ordinary_ability():
    assert ability_mods([ab("blaze")]) == {}


def test_type_list_has_all_18_types_once():
    from pokedex_rag.typechart import TYPES
    assert len(TYPES) == 18
    assert len(set(TYPES)) == 18


def test_ability_modifiers_only_use_known_types():
    from pokedex_rag.typechart import ABILITY_MODS, TYPES
    for ability, mods in ABILITY_MODS.items():
        assert set(mods) <= set(TYPES), ability


# ---------- TypeChart on a tiny hand-made chart ----------

def small_chart():
    from pokedex_rag.typechart import TypeChart
    return TypeChart({
        "fire": {"double_damage_to": ["grass", "ice"], "half_damage_to": ["water", "fire"], "no_damage_to": []},
        "ground": {"double_damage_to": ["fire", "electric"], "half_damage_to": ["grass"], "no_damage_to": ["flying"]},
        "electric": {"double_damage_to": ["water", "flying"], "half_damage_to": ["grass"], "no_damage_to": ["ground"]},
    })


def test_chart_multiplies_dual_types():
    chart = small_chart()
    assert chart.eff("fire", ["grass", "ice"]) == 4
    assert chart.eff("fire", ["water", "grass"]) == 1
    assert chart.eff("ground", ["fire", "flying"]) == 0


def test_unlisted_matchups_are_neutral():
    chart = small_chart()
    assert chart.eff("fire", ["normal"]) == 1
    assert chart.eff("water", ["fire"]) == 1  # water has no relations in this small chart


def test_eff_vs_applies_guaranteed_ability():
    chart = small_chart()
    rotom_wash = {"types": ["electric", "water"], "abilities": [ab("levitate")]}
    assert chart.eff_vs("ground", rotom_wash) == 0
    bronzong = {"types": ["steel", "psychic"], "abilities": [ab("levitate"), ab("heatproof")]}
    assert chart.eff_vs("ground", bronzong) == 1


def test_summarize_defense_groups_multipliers():
    chart = small_chart()
    summary = chart.summarize_defense(["grass", "ice"])
    assert summary["4x weak"] == ["fire"]
    assert summary["resists (0.5x)"] == ["electric", "ground"]  # in TYPES order
    assert "immune" not in summary


def test_defensive_profile_covers_every_type():
    from pokedex_rag.typechart import TYPES
    prof = small_chart().defensive_profile(["grass"])
    assert set(prof) == set(TYPES)
    assert prof["fire"] == 2 and prof["ground"] == 0.5 and prof["normal"] == 1


def test_defensive_profile_applies_ability_mods():
    prof = small_chart().defensive_profile(["fire"], mods={"ground": (0, "levitate")})
    assert prof["ground"] == 0


def test_summarize_defense_reports_immunities_and_quarter_resists():
    from pokedex_rag.typechart import TypeChart
    chart = TypeChart({
        "ground": {"double_damage_to": [], "half_damage_to": [], "no_damage_to": ["flying"]},
        "grass": {"double_damage_to": [], "half_damage_to": ["fire", "flying"], "no_damage_to": []},
    })
    summary = chart.summarize_defense(["fire", "flying"])
    assert summary["immune"] == ["ground"]
    assert summary["resists (0.25x)"] == ["grass"]


def test_summarize_defense_omits_empty_groups():
    from pokedex_rag.typechart import TypeChart
    assert TypeChart({}).summarize_defense(["normal"]) == {}


def test_eff_with_unknown_type_is_neutral():
    assert small_chart().eff("fire", ["unknowntype"]) == 1


def test_eff_with_unknown_attacking_type_is_neutral():
    assert small_chart().eff("unknowntype", ["grass"]) == 1
