"""Reading a playlist from Roon never touches a zone or an action."""

import pytest

from backend import roon_control


class FakeRoon:
    def __init__(self, playlists):
        self.playlists, self.open, self.calls = playlists, None, []

    def _items(self):
        if self.open is None:
            return [{"title": t, "item_key": f"p{n}", "hint": "list"} for n, t in enumerate(self.playlists)]
        tracks = self.playlists[self.open]
        return [{"title": "Play Playlist", "item_key": "play", "hint": "action_list"}] + [
            {"title": t, "subtitle": "Someone", "item_key": f"t{n}", "hint": "action_list"} for n, t in enumerate(tracks)]

    def browse_browse(self, opts):
        self.calls.append(opts)
        if opts.get("pop_all"):
            self.open = None
        if "item_key" in opts:
            self.open = list(self.playlists)[int(opts["item_key"][1:])]
        return {"action": "list", "list": {"count": len(self._items())}}

    def browse_load(self, opts):
        self.calls.append(opts)
        return {"items": self._items()[opts["offset"]:opts["offset"] + opts["count"]]}


@pytest.fixture
def roon(monkeypatch):
    fake = FakeRoon({"Other": ["x"], "Mijn wens": [f"Song {n}" for n in range(230)]})
    monkeypatch.setitem(roon_control._state, "api", fake)
    monkeypatch.setitem(roon_control._state, "status", "connected")
    return fake


def test_reads_every_page_without_a_zone_or_an_action(roon):
    assert roon_control.playlist_titles("Mijn wens") == [f"Song {n}" for n in range(230)]
    assert all("zone_or_output_id" not in c for c in roon.calls)
    assert [c["item_key"] for c in roon.calls if "item_key" in c] == ["p1"]


def test_unknown_playlist_is_none(roon):
    assert roon_control.playlist_titles("Nope") is None


def test_not_connected_raises(monkeypatch):
    monkeypatch.setitem(roon_control._state, "api", None)
    with pytest.raises(RuntimeError):
        roon_control.playlist_titles("Mijn wens")
