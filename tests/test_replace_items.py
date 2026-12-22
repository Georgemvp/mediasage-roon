"""Replacing a playlist keeps the tracks that are in both the old and the new version."""

from types import SimpleNamespace as Track

import pytest

from backend.plex_client import PlexClient


class FakePlaylist:
    """Behaves like Plex: adding a track that is already there does nothing, and items() is cached until reload()."""

    def __init__(self, keys):
        self.now = [Track(ratingKey=k) for k in keys]
        self.cache = list(self.now)
        self.moves = 0

    def items(self):
        return self.cache

    def reload(self):
        self.cache = list(self.now)

    def addItems(self, items):
        self.now += [i for i in items if i.ratingKey not in self.keys()]

    def removeItems(self, items):
        gone = {i.ratingKey for i in items}
        self.now = [i for i in self.now if i.ratingKey not in gone]

    def moveItem(self, item, after=None):
        self.moves += 1
        moving = next(i for i in self.now if i.ratingKey == item.ratingKey)
        self.now.remove(moving)
        at = 0 if after is None else self.keys().index(after.ratingKey) + 1
        self.now.insert(at, moving)

    def keys(self):
        return [i.ratingKey for i in self.now]


@pytest.mark.parametrize("old,new", [
    ([1, 2, 3], [4, 5, 6]),
    ([1, 2, 3], [1, 3]),
    ([1, 2, 3], [1, 2, 3, 4]),
    ([1, 2, 3], [5, 3, 1, 6, 2]),
    ([], [2, 1]),
    ([1, 2], [2, 2, 1]),
])
def test_holds_exactly_the_new_tracks_in_order(old, new):
    playlist = FakePlaylist(old)
    assert PlexClient._replace_items(playlist, [Track(ratingKey=k) for k in new]) is None
    assert playlist.keys() == list(dict.fromkeys(new))


def test_no_moves_without_overlap():
    playlist = FakePlaylist([1, 2])
    PlexClient._replace_items(playlist, [Track(ratingKey=k) for k in (3, 4)])
    assert playlist.moves == 0
