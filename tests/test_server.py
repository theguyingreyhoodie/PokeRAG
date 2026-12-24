"""Tests for the API's helpers. Uses a stand-in Pokédex, so no built dataset is needed."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("chromadb")
pytest.importorskip("httpx")

from fastapi import HTTPException  # noqa: E402

from pokedex_rag import server  # noqa: E402


def test_public_record_hides_moves_and_caches():
    record = {"name": "garchomp", "types": ["dragon", "ground"], "moves": ["earthquake"], "_mods": {"x": 1}}
    assert server.public_record(record) == {"name": "garchomp", "types": ["dragon", "ground"]}


class FakeDex:
    def resolve(self, name):
        return {"garchomp": "garchomp", "gengar": "gengar"}.get(name.lower())


@pytest.fixture
def fake_dex(monkeypatch):
    monkeypatch.setattr(server, "get_pokedex", lambda: FakeDex())


def test_resolve_all_strips_spaces_and_skips_blanks(fake_dex):
    assert server.resolve_all(["  Garchomp ", "", "   ", "gengar"]) == ["garchomp", "gengar"]


def test_resolve_all_reports_unknown_names(fake_dex):
    with pytest.raises(HTTPException) as err:
        server.resolve_all(["garchomp", " Fakemon "])
    assert err.value.status_code == 400 and "Unknown Pokémon: Fakemon" in err.value.detail
