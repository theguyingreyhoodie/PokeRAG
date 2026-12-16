"""Tests for the Query defaults the router starts from. These need no built dataset."""

from pokedex_rag.router import Query


def test_defaults():
    q = Query(text="hi")
    assert q.intent == "lookup"
    assert q.pokemon == [] and q.types == [] and q.numeric == []
    assert q.region is None and q.stat is None
    assert q.descending is True
    assert not (q.allow_legendary or q.allow_mega or q.evo_trade or q.evo_friendship)


def test_list_fields_are_not_shared_between_queries():
    a, b = Query(text="a"), Query(text="b")
    a.pokemon.append("garchomp")
    a.numeric.append(("spe", ">", 100))
    assert b.pokemon == [] and b.numeric == []
