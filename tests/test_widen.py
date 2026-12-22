"""Guessed genres are a preference when hardly any track carries them."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from backend import widen


def track(key, artist):
    return SimpleNamespace(rating_key=key, artist=artist)


def test_bonus_for_tagged_same_artist_and_named():
    tracks = [track("1", "Mazzy Star"), track("2", "Mazzy Star"), track("3", "Sparklehorse"), track("4", "Abba"),
              track("5", "Various Artists")]
    assert set(widen.bonuses({"1"}, tracks, ["sparklehorse"])) == {"1", "2", "3"}


def test_a_tagged_compilation_does_not_lift_every_compilation():
    tracks = [track("1", "Various Artists"), track("2", "Various Artists")]
    assert set(widen.bonuses({"1"}, tracks, [])) == {"1"}


def test_failing_ai_is_not_fatal():
    llm = MagicMock()
    llm.analyze.side_effect = RuntimeError("down")
    assert widen.fitting_artists(llm, "indie") == ([], None)
    llm = MagicMock()
    llm.parse_json_response.return_value = {"no": "list"}
    assert widen.fitting_artists(llm, "indie")[0] == []
