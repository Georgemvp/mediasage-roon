"""Adjusting a playlist: tracks that stay, tracks that are gone, and the ideas and Roon matches around it."""

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from backend import generator, library_cache, listening, roon_control
from backend.models import Track


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("LISTENBRAINZ_USER", "someone")
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album, parent_rating_key) VALUES (?,?,?,?,?)",
                     [(str(n), f"T{n}", f"A{n}", "X", f"9{n}") for n in range(1, 9)])
    conn.commit()
    conn.close()


def test_kept_tracks_stay_and_are_not_picked_twice(monkeypatch):
    pool = [Track(rating_key=str(n), title=f"T{n}", artist=f"A{n}", album="X", duration_ms=1) for n in range(1, 9)]
    monkeypatch.setattr(generator, "NARRATIVE_RETRY_DELAY", 0)
    monkeypatch.setattr(generator, "_get_tracks_from_cache_or_plex", lambda *a, **k: pool)
    monkeypatch.setattr(generator, "generate_narrative", lambda *a: ("T", "n"))
    llm = MagicMock()
    llm.generate.return_value = MagicMock(input_tokens=1, output_tokens=1, total_tokens=2, estimated_cost=lambda: 0)
    llm.parse_json_response.return_value = [{"artist": f"A{n}", "title": f"T{n}"} for n in (7, 1, 2, 3, 4)]
    monkeypatch.setattr(generator, "get_llm_client", lambda: llm)
    monkeypatch.setattr(generator, "get_current_media_client", lambda: MagicMock())
    chunks = list(generator.generate_playlist_stream(prompt="x", genres=[], decades=[], track_count=4, keep_keys=["7", "5"]))
    keys = [t["rating_key"] for c in chunks if c.startswith("event: tracks")
            for t in json.loads(c.partition("data: ")[2])["batch"]]
    assert sorted(keys) == ["1", "2", "5", "7"]
    assert "- A7 - T7" in llm.generate.call_args.args[0]


def test_tracks_by_keys_keeps_the_order():
    assert [t["rating_key"] for t in library_cache.get_tracks_by_keys(["5", "404", "2", "5"])] == ["5", "2"]


def test_ideas_tell_lately_from_long_ago():
    now = datetime(2026, 12, 22, 20, 0, tzinfo=timezone.utc)
    ts, day = int(now.timestamp()), 86400
    rows = [(ts - n * day - 7200, "Now", f"n{n}") for n in range(1, 6)]
    rows += [(ts - (200 + n) * day, "Then", f"t{n}") for n in range(10)]
    rows += [(ts - (300 + n) * day, "Now", f"o{n}") for n in range(10)]
    rows += [(ts - n * day - 60, "Various Artists", f"v{n}") for n in range(1, 9)]
    conn = listening._conn()
    conn.executemany("INSERT INTO listens (listened_at, artist, title) VALUES (?, ?, ?)", rows)
    conn.commit()
    conn.close()
    ideas = listening.ideas(now)
    assert ideas["missed"] == ["Then"]
    assert ideas["moment"] + ideas["lately"] == ["Now"]


def test_now_playing_finds_the_album(monkeypatch):
    zones = {"z1": {"display_name": "Keuken", "state": "playing", "now_playing": {
                 "seek_position": 12, "length": 200, "three_line": {"line1": "T3", "line2": "A3 / Someone", "line3": "X"}}},
             "z2": {"display_name": "Bureau", "state": "stopped"}}
    monkeypatch.setitem(roon_control._state, "api", MagicMock(zones=zones))
    monkeypatch.setitem(roon_control._state, "status", "connected")
    roon_control._matched.clear()
    [zone] = roon_control.now_playing()
    assert (zone["zone"], zone["rating_key"], zone["album_key"], zone["position"]) == ("Keuken", "3", "93", 12)


def test_history_adds_roon_plays_that_were_not_scrobbled():
    conn = listening._conn()
    conn.executemany("INSERT INTO listens (listened_at, artist, title, rating_key) VALUES (?, ?, ?, ?)",
                     [(100000, "A1", "T1", "1"), (101000, "A1", "T1", "1")])
    conn.execute("CREATE TABLE IF NOT EXISTS roon_plays (started_at REAL, zone TEXT, artist TEXT, title TEXT, album TEXT, "
                 "length_s REAL, played_s REAL, outcome TEXT, rating_key TEXT)")
    conn.executemany("INSERT INTO roon_plays (started_at, zone, artist, title, outcome, rating_key) VALUES (?, 'z', ?, ?, ?, ?)",
                     [(100100, "A1", "T1", "completed", "1"), (105000, "A2", "T2", "completed", "2"),
                      (106000, "A3", "T3", "skipped", "3")])
    conn.commit()
    conn.close()
    assert [r[3] for r in listening.history()] == ["T1", "T1", "T2"]
    out = listening.recent(now=110000)
    assert [r["title"] for r in out["recent"]] == ["T2", "T1"]
    assert (out["artists"][0]["plays"], out["artists"][0]["album_key"]) == (2, "91")


def test_one_track_per_artist_except_the_ones_you_name(monkeypatch):
    pool = [Track(rating_key=f"{a}{n}", title=f"{a} song {n}", artist=a, album="X", duration_ms=1)
            for a in ("Dire Straits", "Camel") for n in range(5)]
    pool += [Track(rating_key=f"o{n}", title=f"T{n}", artist=f"Other {n}", album="X", duration_ms=1) for n in range(6)]
    monkeypatch.setattr(generator, "NARRATIVE_RETRY_DELAY", 0)
    monkeypatch.setattr(generator, "_get_tracks_from_cache_or_plex", lambda *a, **k: pool)
    monkeypatch.setattr(generator, "generate_narrative", lambda *a: ("T", "n"))
    llm = MagicMock()
    llm.generate.return_value = MagicMock(input_tokens=1, output_tokens=1, total_tokens=2, estimated_cost=lambda: 0)
    llm.parse_json_response.return_value = [{"artist": t.artist, "title": t.title} for t in pool]
    monkeypatch.setattr(generator, "get_llm_client", lambda: llm)
    monkeypatch.setattr(generator, "get_current_media_client", lambda: MagicMock())
    chunks = list(generator.generate_playlist_stream(prompt="In de sfeer van Dire Straits", genres=[], decades=[],
                                                     track_count=10, genre_hint=True))
    artists = [t["artist"] for c in chunks if c.startswith("event: tracks")
               for t in json.loads(c.partition("data: ")[2])["batch"]]
    assert (artists.count("Dire Straits"), artists.count("Camel"), len(artists)) == (3, 1, 10)
