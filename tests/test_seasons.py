"""Fork addition: date-aware playlists (backend/seasons.py) and editing schedules."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend import library_cache, roon_export, scheduler, seasons


def test_easter():
    assert seasons.easter(2026) == date(2026, 4, 5)
    assert seasons.easter(2027) == date(2027, 3, 28)


def test_december_context():
    day = date(2026, 12, 19)
    text = seasons.context(day, "subtle")
    assert "Saturday 19 December 2026" in text and "winter" in text
    assert "Christmas (in 6 days)" in text and "Sinterklaas" not in text
    assert "at most two or three" in text
    assert "up to about a third" in seasons.context(day, "strong")
    assert seasons.context(day, "off") == ""
    assert seasons.describe_nl(day)["seizoen"] == "winter"
    assert seasons.describe_nl(date(2026, 11, 30))["seizoen"] == "herfst"


def test_turn_of_the_year_and_january():
    assert any("New Year's Eve (tomorrow)" in m for m in seasons.describe_nl(date(2026, 12, 30))["momenten"])
    assert "New Year's Eve (just past)" in seasons.context(date(2027, 1, 1), "subtle")
    jan = seasons.context(date(2027, 1, 14), "subtle")
    assert "start of a new year" in jan and "Christmas" not in jan


def test_kings_day_moves_off_sunday():
    assert "King's Day" in seasons.context(date(2025, 4, 26), "subtle")   # 27 Apr 2025 is a Sunday
    assert "King's Day" not in seasons.context(date(2025, 4, 27), "subtle")


def test_keyword_tracks_only_when_seasonal():
    pool = [SimpleNamespace(rating_key=str(i), title=t, album="A") for i, t in
            enumerate(["White Christmas", "Moondance", "Winter Song", "Last Christmas", "Newgrange"])]
    hits = {t.title for t in seasons.keyword_tracks(pool, date(2026, 12, 19), "subtle")}
    assert hits == {"White Christmas", "Winter Song", "Last Christmas"}
    assert seasons.keyword_tracks(pool, date(2026, 12, 19), "off") == []
    assert seasons.keyword_tracks(pool, date(2026, 6, 1), "strong") == []


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "DATA_DIR", tmp_path)
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("ROON_PLAYLIST_DIR", str(tmp_path / "roon"))
    (tmp_path / "roon").mkdir()
    return tmp_path


def schedule():
    return scheduler.create_schedule(
        playlist_id="77", playlist_title="Regen", server_id="s",
        request={"prompt": "rustig", "genres": [], "decades": [], "refinement_answers": ["ja"],
                 "refinement_questions": ["Akoestisch?"]},
        frequency="daily", hour=12, tz_name="Europe/Amsterdam")


def test_update_request_validates_and_resets_answers(db):
    s = schedule()
    updated = scheduler.update_request(s["id"], {"prompt": "kerstig en warm", "seasonal": "strong", "track_count": 30})
    assert updated["request"]["prompt"] == "kerstig en warm" and updated["prompt"] == "kerstig en warm"
    assert updated["request"]["seasonal"] == "strong" and updated["request"]["track_count"] == 30
    assert updated["request"]["refinement_answers"] is None
    with pytest.raises(ValueError):
        scheduler.update_request(s["id"], {"seasonal": "heel erg"})
    with pytest.raises(ValueError):
        scheduler.update_request(s["id"], {"server_id": "x"})
    assert scheduler.update_request("nope", {"prompt": "x"}) is None


def test_rename_and_delete_everywhere(db, monkeypatch):
    s = schedule()
    (db / "roon" / "Regen.m3u8").write_text("#EXTM3U\n")
    plex = MagicMock()
    plex.delete_playlist.return_value = True
    monkeypatch.setattr(scheduler, "get_current_media_client", lambda: plex)
    renamed = scheduler.rename(s["id"], "  Winterregen ")
    assert renamed["playlist_title"] == "Winterregen"
    plex.rename_playlist.assert_called_once_with("77", "Winterregen")
    assert (db / "roon" / "Winterregen.m3u8").exists() and not (db / "roon" / "Regen.m3u8").exists()
    with pytest.raises(ValueError):
        scheduler.rename(s["id"], " ")
    gone = scheduler.delete_playlist_everywhere(scheduler.get_schedule(s["id"]))
    assert gone == {"media_server": True, "roon": True}
    assert not (db / "roon" / "Winterregen.m3u8").exists()
    assert roon_export.delete_playlist("Winterregen") is False


def test_generator_adds_season_text(monkeypatch):
    """The date reaches the AI and the request saved for scheduling."""
    import json

    from backend import generator
    from backend.models import Track

    monkeypatch.setattr(library_cache, "has_cached_tracks", lambda: False)
    tracks = [Track(rating_key=str(i), title=f"T{i}", artist=f"A{i}", album="X", duration_ms=1) for i in range(3)]
    media = MagicMock()
    media.get_random_tracks.return_value = tracks
    monkeypatch.setattr(generator, "get_current_media_client", lambda: media)
    saved = {}
    monkeypatch.setattr(library_cache, "save_result", lambda **kw: saved.update(kw) or "r1")
    llm = MagicMock()
    llm.generate.return_value = MagicMock(input_tokens=1, output_tokens=1, total_tokens=2, estimated_cost=lambda: 0)
    llm.parse_json_response.return_value = [{"artist": "A1", "title": "T1"}]
    monkeypatch.setattr(generator, "get_llm_client", lambda: llm)
    monkeypatch.setattr(generator, "generate_narrative", lambda *a: ("T", "n"))
    events = list(generator.generate_playlist_stream(prompt="x", genres=[], decades=[], seasonal="strong",
                                                     today=date(2026, 12, 24)))
    prompt = llm.generate.call_args[0][0]
    assert "Time of year: Today is Thursday 24 December 2026" in prompt and "Christmas (tomorrow)" in prompt
    assert saved["request"]["seasonal"] == "strong"
    assert any(e.startswith("event: complete") for e in events)
    llm.generate.reset_mock()
    list(generator.generate_playlist_stream(prompt="x", genres=[], decades=[], seasonal="off",
                                            today=date(2026, 12, 24)))
    assert "Time of year" not in llm.generate.call_args[0][0]
    assert json.dumps(saved["request"])
