"""Fork addition: familiar against new in a playlist, and the listener's profile (backend/balance.py)."""

import random
import time
from types import SimpleNamespace

import pytest

from backend import balance, generator, library_cache, listening, runlog, sonic
from backend.models import Track

DAY = 86400


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("LISTENBRAINZ_USER", "someone")
    balance._cache.clear()
    yield
    balance._cache.clear()


def listen(plays):
    conn = listening._conn()
    conn.executemany("INSERT OR IGNORE INTO listens (listened_at, artist, title) VALUES (?, ?, ?)", plays)
    conn.commit()
    conn.close()


def track(key, artist, title):
    return Track(rating_key=key, title=title, artist=artist, album="Album", duration_ms=200000, genres=[], art_url="")


def test_groups_and_your_own_mix():
    now = int(time.time())
    listen([(now - 200 * DAY + i, "Dire Straits", f"Old {i}") for i in range(100)]     # long ago: known, not in the mix
           + [(now - 10 * DAY + i, "Dire Straits", f"Old {i}") for i in range(60)]     # heard before
           + [(now - 5 * DAY + i, "Dire Straits", f"Fresh {i}") for i in range(30)]    # new song, known artist
           + [(now - 3 * DAY + i, f"Newcomer {i}", "Hello") for i in range(10)])       # new artist
    g = balance.groups([track("1", "Dire Straits", "Old 1 (Remastered)"), track("2", "Dire Straits", "Never played"),
                        track("3", "Nobody Yet", "Song"), track("4", "Newcomer 1", "Another")])
    assert g == {"1": "heard", "2": "artist", "3": "new", "4": "new"}     # one play does not make a known artist
    assert balance.own_mix() == {"heard": 0.6, "artist": 0.3, "new": 0.1}


def test_what_an_app_can_show_per_track(monkeypatch):
    from fastapi.testclient import TestClient

    from backend import taste
    from backend.main import app

    now = int(time.time())
    listen([(now - 9 * DAY + i, "Dire Straits", f"Old {i}") for i in range(120)])
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album, user_rating) VALUES (?, ?, ?, 'Album', ?)",
                     [("1", "Old 1", "Dire Straits", 10), ("2", "Never played", "Dire Straits", None),
                      ("3", "Song", "Nobody Yet", 4)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(taste, "ranks", lambda: ({"1": 0.987, "3": 0.2}, {}))
    got = TestClient(app).get("/api/tracks/taste?keys=1,2,3,404,x").json()["tracks"]
    assert got == {"1": {"favourite": True, "group": "heard", "taste": 0.99},
                   "2": {"favourite": False, "group": "artist"},              # no sound analysis yet: no place
                   "3": {"favourite": False, "group": "new", "taste": 0.2}}   # unknown keys are left out

    def broken():
        raise RuntimeError("no model")
    monkeypatch.setattr(taste, "ranks", broken)
    assert balance.describe(["1"]) == {"1": {"favourite": True, "group": "heard"}}


def test_artwork_is_the_album_you_play_most():
    now = int(time.time())
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album, parent_rating_key) VALUES (?, ?, 'Dire Straits', ?, ?)",
                     [("1", "So Far Away", "Brothers in Arms", "a1"), ("2", "Sultans of Swing", "Dire Straits", "a2")])
    conn.commit()
    conn.close()
    conn = listening._conn()
    conn.executemany("INSERT INTO listens (listened_at, rating_key, artist, title) VALUES (?, ?, 'Dire Straits', ?)",
                     [(now - DAY - i * 500, "2" if i else "1", "Sultans of Swing" if i else "So Far Away") for i in range(4)])
    conn.commit()
    conn.close()
    assert balance.artist_albums(["Dire Straits", "Queen"]) == {"Dire Straits": "a2"}


def test_no_history_says_nothing():
    assert balance.groups([track("1", "A", "B")]) == {} and balance.profile_text() == ""


def average(results):
    rng = random.Random(4)
    draws = [balance.shares(rng, results) for _ in range(400)]
    assert all(abs(sum(d.values()) - 1) < 1e-9 and min(d.values()) >= balance.FLOOR - 1e-9 for d in draws)
    return {g: sum(d[g] for d in draws) / len(draws) for g in balance.GROUPS}


def test_a_group_you_skip_shrinks_and_one_you_sit_through_grows():
    none = {g: {"heard": 0, "skipped": 0} for g in balance.GROUPS}
    likes_new = {"heard": {"heard": 20, "skipped": 20}, "artist": {"heard": 30, "skipped": 10},
                 "new": {"heard": 38, "skipped": 2}}
    dislikes_new = {"heard": {"heard": 38, "skipped": 2}, "artist": {"heard": 38, "skipped": 2},
                    "new": {"heard": 5, "skipped": 35}}
    start, more, less = average(none), average(likes_new), average(dislikes_new)
    assert more["new"] > start["new"] > less["new"]
    assert start["heard"] <= balance.HEARD_MAX + 0.01


def test_only_playlists_you_listened_to_count():
    runlog.write("runs", {"run_id": "a", "tracks": [{"rating_key": str(i), "group": "new"} for i in range(5)]})
    runlog.write("runs", {"run_id": "b", "tracks": [{"rating_key": str(i), "group": "heard"} for i in range(5)]})
    runlog.write("feedback", {"run_id": "a", "heard": 4, "heard_keys": ["0", "1", "2", "3"], "skipped_keys": ["3", "4"]})
    runlog.write("feedback", {"run_id": "b", "heard": 0, "heard_keys": [], "skipped_keys": []})
    out = balance.outcomes()
    assert out["new"] == {"heard": 3, "skipped": 2} and out["heard"] == {"heard": 0, "skipped": 0}


def test_quotas_add_up():
    for count in (5, 13, 25, 40):
        q = balance.quotas(count, {"heard": 0.38, "artist": 0.46, "new": 0.16})
        assert sum(q.values()) == count
    assert balance.quotas(25, {"heard": 0.37, "artist": 0.46, "new": 0.17}) == {"heard": 9, "artist": 12, "new": 4}


def test_profile_names_favourites_and_finds():
    now = int(time.time())
    listen([(now - 400 * DAY + i, "Supertramp", f"S{i}") for i in range(20)]
           + [(now - 5 * DAY + i * 1000, "Mark Knopfler", f"M{i}") for i in range(5)]
           + [(now - i * DAY, "Prefab Sprout", "When Love Breaks Down") for i in range(1, 4)])
    p = balance.profile()
    assert p["lately"][0] == "Mark Knopfler" and p["favourites"] == ["Supertramp"]
    assert p["finds"] == ["Prefab Sprout - When Love Breaks Down"]
    assert "Supertramp" in balance.profile_text(p) and "request comes first" in balance.profile_text(p)


def test_taste_and_quota_decide_between_the_ais_picks():
    tracks = [track(str(i), f"Artist {i}", f"Title {i}") for i in range(6)]
    picks = [{"n": i + 1, "artist": f"Artist {i}", "title": f"Title {i}"} for i in range(6)]
    places = {"0": 0.9, "1": 0.0, "2": 0.85, "3": 0.99, "4": 0.9, "5": 0.9}
    order = generator._weigh_by_taste(picks, tracks, places, {}, None)
    assert [p["n"] for p in order][:3] == [1, 3, 4]
    # the second pick is far from the taste: it drops; among the close ones the AI's own order stands, not the closest
    groups = {"0": "heard", "1": "heard", "2": "heard", "3": "artist", "4": "new", "5": "new"}
    order = generator._weigh_by_taste(picks, tracks, places, groups, {"heard": 1, "artist": 1, "new": 1})
    assert {p["n"] for p in order[:3]} == {1, 4, 5}              # one of each group first, the rest as spares
    assert len(order) == 6
    lost = [{"artist": "Not There", "title": "Zzz"}, *picks]
    assert generator._weigh_by_taste(lost, tracks, places, {}, None)[0]["artist"] == "Not There"


def test_exploring_leans_towards_your_taste():
    pool = [SimpleNamespace(rating_key=str(i)) for i in range(1000)]
    weights = {str(i): 1.0 if i < 200 else 0.05 for i in range(1000)}
    picked = sonic.rank_pool(pool, {}, 100, rng=random.Random(1), explore_weights=weights)
    near = sum(int(t.rating_key) < 200 for t in picked)
    assert len(picked) == 100 and 60 < near < 100                # mostly near, never only near


def test_the_ai_reads_taste_and_familiarity_per_track():
    assert generator._taste_note(0.87, "artist") == "taste close, unheard"
    assert generator._taste_note(0.6, "heard") == "heard" and generator._taste_note(0.1, "new") == "taste far, new artist"
    assert generator._taste_note(None, None) == ""
