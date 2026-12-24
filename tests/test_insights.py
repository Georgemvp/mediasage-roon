"""Fork addition: run history, thumbs, weekly summary, covers, language and Roon control."""

import io
import time
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend import covers, generator, library_cache, listening, roon_control, scheduler

REQUEST = {"prompt": "rainy day jazz", "genres": [], "decades": [], "track_count": 2}


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "DATA_DIR", tmp_path)
    monkeypatch.setattr(library_cache, "_schema_initialized", False)


def make_schedule():
    return scheduler.create_schedule(playlist_id="100", playlist_title="Dagdeelmix · Vrijdagavond", server_id="s",
                                     request=REQUEST, frequency="dayparts", hour=5, tz_name="UTC")


def test_run_history_with_reasons_and_reports():
    s = make_schedule()
    scheduler.record_run(s["id"], ["1", "2"], label="Vrijdagavond", cost=0.02, duration_s=80, reasons={"1": "warm"})
    scheduler.attach_report(s["id"], {"heard": 1, "total": 2, "skipped": 1, "heard_keys": ["1"]})
    time.sleep(0.01)
    scheduler.record_run(s["id"], ["3", "4"], label="Vrijdagnacht", reasons={"3": "calm"})
    runs = scheduler.history(s["id"])
    assert [r["label"] for r in runs] == ["Vrijdagnacht", "Vrijdagavond"]
    assert runs[1]["report"] == {"heard": 1, "total": 2, "skipped": 1} and runs[0]["report"] is None
    assert runs[1]["duration_s"] == 80 and runs[1]["tracks"] == 2
    assert scheduler.latest_reasons(s["id"]) == {"3": "calm"}
    assert scheduler.recent_run_keys(s["id"], 2) == ["3", "4", "1", "2"]


def test_bans_per_schedule_and_everywhere():
    listening.ban("1", "a")
    listening.ban("2")
    assert set(listening.banned("a")) == {"1", "2"}
    assert listening.banned("b") == ["2"]
    listening.unban("1", "a")
    assert listening.banned("a") == ["2"]
    # Without ListenBrainz the global bans still keep a track out
    assert listening.feedback() == ({}, {"2"})


def test_week_summary(monkeypatch):
    monkeypatch.setenv("LISTENBRAINZ_USER", "x")
    monkeypatch.setenv("TZ", "UTC")
    now = int(time.time())
    conn = listening._conn()
    conn.executemany("INSERT INTO listens (listened_at, artist, title, duration_ms, rating_key) VALUES (?, ?, ?, ?, ?)",
                     [(now - 100, "A", "T1", 1, "1"), (now - 300, "A", "T2", 1, "2"), (now - 500, "B", "X", 1, "9")])
    conn.commit()
    conn.close()
    schedules = [{"id": "s1", "playlist_title": "Mix"}, {"id": "s2", "playlist_title": "Fiets"}]
    runs = {"s1": [{"run_at": "2999-01-01T00:00:00+00:00", "report": {"skipped": 2}}], "s2": []}
    week = listening.week_summary(schedules, runs, {"s1": ["1", "2"], "s2": ["5"]})
    assert week["listens"] == 3 and week["from_mixes"] == 2
    assert week["playlists"][0] == {"id": "s1", "name": "Mix", "heard": 2, "skipped": 2}
    assert week["best_moment"]


def test_cover_render_and_upload():
    from PIL import Image

    tile = io.BytesIO()
    Image.new("RGB", (50, 50), (200, 10, 10)).save(tile, "PNG")
    png = covers.render([tile.getvalue()] * 4, "Zaterdagavond", "Dagdeelmix")
    img = Image.open(io.BytesIO(png))
    assert img.size == (covers.SIZE, covers.SIZE)
    assert img.getpixel((10, 10))[0] > 150  # art in the top-left tile

    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album, parent_rating_key) VALUES (?,?,?,?,?)",
                     [(str(i), "t", "a", "b", f"al{i % 5}") for i in range(10)])
    conn.commit()
    conn.close()
    media = MagicMock()
    media.album_art.return_value = tile.getvalue()
    assert covers.update(media, "100", [str(i) for i in range(10)], "Zaterdagavond")
    assert media.album_art.call_count == 4
    media.upload_playlist_poster.assert_called_once()


def test_playlist_language(monkeypatch):
    monkeypatch.delenv("PLAYLIST_LANGUAGE", raising=False)
    assert generator.playlist_language() == ""
    monkeypatch.setenv("PLAYLIST_LANGUAGE", "Dutch")
    assert generator.playlist_language() == "Dutch"


def test_roon_status_and_play_without_connection(monkeypatch):
    monkeypatch.setitem(roon_control._state, "api", None)
    monkeypatch.setitem(roon_control._state, "status", "waiting")
    st = roon_control.status()
    assert st["zones"] == [] and "Extensions" in st["hint"]
    with pytest.raises(RuntimeError):
        roon_control.play_playlist("z", "Mix")


def test_roon_play_uses_the_playlist_name(monkeypatch):
    api = MagicMock()
    api.zones = {"z1": {"display_name": "Woonkamer", "state": "playing",
                        "now_playing": {"three_line": {"line1": "Song", "line2": "Artist"}}}}
    api.play_media.return_value = True
    monkeypatch.setitem(roon_control._state, "api", api)
    monkeypatch.setitem(roon_control._state, "status", "connected")
    assert roon_control.zones()[0] == {"id": "z1", "name": "Woonkamer", "state": "playing",
                                       "now_playing": "Artist - Song"}
    roon_control.play_playlist("z1", "Op de fiets", shuffle=True)
    api.play_media.assert_called_once_with("z1", ["Playlists", "Op de fiets"], "Shuffle")


def test_feedback_endpoint(monkeypatch):
    from backend import main

    s = make_schedule()
    media = MagicMock()
    media.remove_from_playlist.return_value = True
    monkeypatch.setattr(main, "get_current_media_client", lambda: media)
    client = TestClient(main.app)
    r = client.post("/api/feedback", json={"rating_key": "7", "vote": "down", "schedule_id": s["id"]})
    assert r.status_code == 200 and r.json()["removed"] is True
    assert listening.banned(s["id"]) == ["7"]
    r = client.post("/api/feedback", json={"rating_key": "7", "vote": "up", "schedule_id": s["id"]})
    assert r.status_code == 200
    media.rate_track.assert_called_with("7", 10)
    assert listening.banned(s["id"]) == []
    assert client.get(f"/api/schedules/{s['id']}/history").json() == {"runs": []}


def test_allow_takes_back_a_ban_and_leaves_the_rating(monkeypatch):
    from backend import main

    media = MagicMock()
    monkeypatch.setattr(main, "get_current_media_client", lambda: media)
    client = TestClient(main.app)
    assert client.post("/api/feedback", json={"rating_key": "7", "vote": "down"}).status_code == 200
    assert listening.banned() == ["7"]          # without a schedule: in no playlist at all
    assert client.post("/api/feedback", json={"rating_key": "7", "vote": "allow"}).status_code == 200
    assert listening.banned() == []
    media.rate_track.assert_not_called()


def test_a_track_stays_new_after_you_heard_it(monkeypatch, tmp_path):
    """New or familiar is told as it was when the AI picked the track; older runs without it are worked out."""
    from backend import balance, main, runlog

    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    s = make_schedule()
    media = MagicMock()
    media.get_playlist_track_keys.return_value = ["7", "8"]
    monkeypatch.setattr(main, "get_current_media_client", lambda: media)
    monkeypatch.setattr(balance, "describe", lambda keys: {k: {"group": "heard", "taste": 0.5} for k in keys})
    runlog.write("runs", {"schedule_id": s["id"], "outcome": "ok", "tracks": [
        {"rating_key": "7", "group": "new", "taste": 0.91}, {"rating_key": "8"}]})
    tracks = TestClient(main.app).get(f"/api/schedules/{s['id']}/tracks").json()["tracks"]
    assert [(t["rating_key"], t["group"], t["taste"]) for t in tracks] == [("7", "new", 0.91), ("8", "heard", 0.5)]
