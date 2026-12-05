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
