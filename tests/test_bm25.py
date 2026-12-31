"""Tests for the from-scratch BM25 ranker, on a few hand-written documents."""

import pytest

pytest.importorskip("chromadb")  # retrieve.py imports the vector index module

from pokedex_rag.retrieve import BM25, tokenize  # noqa: E402


def doc(i, text, ref, kind="pokemon"):
    return (f"d{i}", text, {"kind": kind, "ref": ref})


DOCS = [
    doc(0, "Garchomp is a Dragon and Ground type with high Attack and Speed.", "garchomp"),
    doc(1, "Gyarados is a Water and Flying type that learns Dragon Dance.", "gyarados"),
    doc(2, "Earthquake is a powerful Ground type move.", "earthquake", kind="move"),
    doc(3, "Garchomp evolves from Gabite at level 48.", "garchomp"),
]


def test_tokenize_drops_stopwords():
    assert tokenize("What is the best Ground type move?") == ["ground", "move"]


def test_best_match_ranks_first():
    assert BM25(DOCS).search("Dragon Dance")[0] == ("pokemon", "gyarados")


def test_results_deduplicated_per_record():
    results = BM25(DOCS).search("garchomp")
    assert results.count(("pokemon", "garchomp")) == 1


def test_k_limits_results():
    assert len(BM25(DOCS).search("ground dragon", k=1)) == 1


def test_no_match_returns_empty():
    assert BM25(DOCS).search("zzzz") == []


def test_empty_corpus_does_not_crash():
    assert BM25([]).search("garchomp") == []


def test_rare_term_outranks_common_term():
    # "gabite" appears once, "ground" three times, so a match on the rare word should rank first.
    assert BM25(DOCS).search("ground gabite")[0] == ("pokemon", "garchomp")


def test_search_is_case_insensitive():
    assert BM25(DOCS).search("EARTHQUAKE") == BM25(DOCS).search("earthquake")
