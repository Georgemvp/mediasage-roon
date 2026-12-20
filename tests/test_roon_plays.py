"""Fork addition: exact plays and skips from Roon, and the sharper ListenBrainz matching (roon_plays, listening)."""

import time

import pytest

from backend import library_cache, listening, roon_plays


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("LISTENBRAINZ_USER", "someone")
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    roon_plays._zones.clear()
    roon_plays._index.update(at=0.0, map={})
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album) VALUES (?,?,?,?)", [
        ("1", "Teardrop", "Massive Attack", "Mezzanine"), ("2", "Angel", "Massive Attack", "Mezzanine"),
        ("3", "Inertia Creeps", "Massive Attack", "Mezzanine"), ("4", "Exchange", "Massive Attack", "Mezzanine"),
        ("5", "Starboy", "The Weeknd", "Starboy"),
    ])
    conn.commit()
    conn.close()


def zone(title, artist, seek, length=300, state="playing"):
    return {"display_name": "Keuken", "state": state,
            "now_playing": {"seek_position": seek, "length": length,
                            "three_line": {"line1": title, "line2": artist, "line3": "Mezzanine"}}}


def test_classify():
    assert roon_plays.classify(290, 300, True) == "completed"
    assert roon_plays.classify(160, 300, True) == "heard"
    assert roon_plays.classify(250, 600, True) == "heard"          # four minutes of a long track counts
    assert roon_plays.classify(20, 300, True) == "skipped"
    assert roon_plays.classify(20, 300, False) == "stopped"        # paused or stopped: not a skip


def test_a_track_change_records_how_far_the_previous_got():
    t = 1000.0
    roon_plays.observe("z", zone("Teardrop", "Massive Attack", 0), t)
    roon_plays.observe("z", zone("Teardrop", "Massive Attack", 25), t + 25)
    roon_plays.observe("z", zone("Angel", "Massive Attack", 0), t + 26)       # next pressed at 0:25
    roon_plays.observe("z", zone("Angel", "Massive Attack", 200), t + 226)
    roon_plays.observe("z", zone("Inertia Creeps", "Massive Attack", 0), t + 227)
    got = roon_plays.plays(0)
    assert [(p[1], p[2]) for p in got] == [("1", "skipped"), ("2", "heard")]


def test_roon_skips_override_the_listenbrainz_guess():
    now = int(time.time())
    since = now - 3600
    for i, (title, seek) in enumerate((("Teardrop", 280), ("Angel", 10), ("Inertia Creeps", 290), ("Exchange", 5))):
        roon_plays.observe("z", zone(title, "Massive Attack", 0), now - 3000 + i * 300)
        roon_plays.observe("z", zone(title, "Massive Attack", seek), now - 3000 + i * 300 + seek)
    roon_plays.observe("z", {"state": "stopped", "now_playing": None}, now - 1000)
    r = listening.playlist_report(["1", "2", "3", "4"], since=__import__("datetime").datetime.fromtimestamp(
        since, __import__("datetime").timezone.utc))
    assert r["source"] == "roon"
    assert r["heard_keys"] == ["1", "3"] and set(r["skipped_keys"]) == {"2", "4"}


def test_an_unmatched_listen_in_the_gap_is_not_a_skip():
    now = int(time.time())
    conn = listening._conn()
    conn.executemany("INSERT INTO listens (listened_at, artist, title, duration_ms, rating_key) VALUES (?,?,?,?,?)", [
        (now - 900, "Massive Attack", "Teardrop", 300000, "1"),
        (now - 600, "Massive Attack & Liz Fraser", "Angel (Live)", 300000, None),   # a version not in the library
        (now - 300, "Massive Attack", "Inertia Creeps", 300000, "3"),
        (now - 10, "Massive Attack", "Exchange", 300000, "4"),
    ])
    conn.commit()
    conn.close()
    r = listening.playlist_report(["1", "2", "3", "4"], since=None)
    # "Angel (Live)" normalises to the playlist's "Angel": heard, not skipped
    assert "2" in r["heard_keys"] and r["skipped"] == 0


def test_matching_by_mbid_and_by_artist_spelling():
    conn = listening._conn()
    from backend import audio
    audio._ensure(conn)
    conn.execute("INSERT INTO audio_features (rating_key, mbid) VALUES ('2', 'mb-angel')")
    conn.commit()
    index = listening._library_index(conn)
    conn.close()
    assert listening.match_key(index, "Somebody Else", "Totally Different", "mb-angel") == "2"
    assert listening.match_key(index, "Weeknd", "Starboy") == "5"              # "The Weeknd"
    assert listening.match_key(index, "Unknown", "Starboy") is None


def test_an_unknown_listen_in_the_gap_makes_it_uncertain():
    now = int(time.time())
    conn = listening._conn()
    conn.executemany("INSERT INTO listens (listened_at, artist, title, duration_ms, rating_key) VALUES (?,?,?,?,?)", [
        (now - 900, "Massive Attack", "Teardrop", 300000, "1"),
        (now - 600, "Massive Attack", "Something Unmatched", 300000, None),
        (now - 300, "Massive Attack", "Inertia Creeps", 300000, "3"),
        (now - 10, "Massive Attack", "Exchange", 300000, "4"),
    ])
    conn.commit()
    conn.close()
    r = listening.playlist_report(["1", "2", "3", "4"], since=None)
    assert r["in_order"] and r["skipped"] == 0 and r["uncertain"] == 1


def test_the_position_from_seek_events_counts():
    """roonapi keeps zones_seek_changed's position on the zone, not in now_playing."""
    t = 1000.0
    roon_plays.observe("z", {**zone("Teardrop", "Massive Attack", 0), "seek_position": 290}, t)  # previous track's
    for s in (60, 150, 280):
        roon_plays.observe("z", {**zone("Teardrop", "Massive Attack", 0), "seek_position": s}, t + s)
    roon_plays.observe("z", {**zone("Angel", "Massive Attack", 0), "seek_position": 281}, t + 300)
    roon_plays.observe("z", {**zone("Angel", "Massive Attack", 0), "seek_position": 8}, t + 308)
    roon_plays.observe("z", zone("Inertia Creeps", "Massive Attack", 0), t + 310)   # next pressed at 0:08
    assert [(p[1], p[2]) for p in roon_plays.plays(0)] == [("1", "completed"), ("2", "skipped")]


def test_joining_mid_track_counts_what_was_already_played():
    t = 1000.0
    roon_plays.observe("z", {**zone("Teardrop", "Massive Attack", 200), "seek_position": 200}, t)
    roon_plays.observe("z", {**zone("Teardrop", "Massive Attack", 200), "seek_position": 290}, t + 90)
    roon_plays.observe("z", zone("Angel", "Massive Attack", 0), t + 100)
    assert [(p[1], p[2]) for p in roon_plays.plays(0)] == [("1", "completed")]


def test_played_to_the_end_counts_more_than_a_scrobble(monkeypatch):
    t = time.time() - 1000
    roon_plays.observe("z", {**zone("Teardrop", "Massive Attack", 0), "seek_position": 0}, t)
    roon_plays.observe("z", {**zone("Teardrop", "Massive Attack", 0), "seek_position": 295}, t + 295)
    roon_plays.observe("z", zone("Angel", "Massive Attack", 0), t + 300)
    assert listening.roon_completed() == {"1": 1}
    scores, _ = listening.feedback()
    assert scores.get("1") == listening.COMPLETED_BONUS


def test_a_play_says_which_playlist_it_came_from_and_whether_radio_was_on(tmp_path):
    import json
    from datetime import datetime, timezone

    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "runs.jsonl").write_text(json.dumps({
        "at": datetime.now(timezone.utc).isoformat(), "outcome": "ok", "schedule": "Dagdeelmix",
        "tracks": [{"rating_key": "1", "artist": "Massive Attack", "title": "Teardrop"}]}) + "\n")
    t = time.time() - 1000
    radio = {"settings": {"shuffle": False, "auto_radio": True}}
    roon_plays.observe("z", {**zone("Teardrop", "Massive Attack", 0), **radio}, t)
    roon_plays.observe("z", {**zone("Angel", "Massive Attack", 0), **radio}, t + 300)
    roon_plays.observe("z", {**zone("Exchange", "Massive Attack", 0), **radio}, t + 600)
    plays = [json.loads(line) for line in (tmp_path / "logs" / "plays.jsonl").read_text().splitlines()]
    assert [(p["title"], p["playlist"], p["auto_radio"]) for p in plays] == [
        ("Teardrop", "Dagdeelmix", True), ("Angel", None, True)]


def test_roon_counts_another_version_and_a_stray_scrobble_makes_no_skips():
    """2026-12-20: Roon matched 'Brothers in Arms [Edited Version]' to another library version, and a scrobble of a
    later song from another playlist turned the unplayed tracks before it into skips."""
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album) VALUES (?,?,?,?)", [
        ("11", "Teardrop (Edit)", "Massive Attack", "Singles"), ("6", "Dissolved Girl", "Massive Attack", "Mezzanine"),
    ])
    conn.commit()
    conn.close()
    now = int(time.time())
    since = now - 3600
    playlist = ["11", "2", "3", "4", "6"]       # the playlist has the edit of Teardrop
    for i, title in enumerate(("Teardrop", "Angel", "Inertia Creeps")):
        t = now - 3000 + i * 300
        roon_plays.observe("z", {**zone(title, "Massive Attack", 0), "seek_position": 0}, t)
        roon_plays.observe("z", {**zone(title, "Massive Attack", 0), "seek_position": 295}, t + 295)
    roon_plays.observe("z", {"state": "stopped", "now_playing": None}, now - 2000)
    lb = listening._conn()
    lb.execute("INSERT INTO listens (listened_at, artist, title, duration_ms, rating_key) VALUES (?,?,?,?,?)",
               (now - 100, "Massive Attack", "Dissolved Girl", 300000, "6"))   # from another playlist
    lb.commit()
    lb.close()
    r = listening.playlist_report(playlist, since=__import__("datetime").datetime.fromtimestamp(
        since, __import__("datetime").timezone.utc))
    assert {"11", "2", "3"} <= set(r["heard_keys"])
    assert r["skipped_keys"] == []
