"""Fork addition: taste beyond sound (backend/affinity.py), on a made-up library and listener."""

import random
import time

import numpy as np
import pytest

from backend import affinity, audio, library_cache, listening, roon_plays, taste

ARTISTS, PER_ARTIST = 200, 15
N = ARTISTS * PER_ARTIST
NOW = 1_800_000_000
DAY = 86400


def add_tracks(conn):
    conn.executemany(
        "INSERT INTO tracks (rating_key, title, artist, album, duration_ms, year, genres, parent_rating_key, "
        "primary_artist, norm_title) VALUES (?, ?, ?, ?, 200000, ?, '[]', ?, ?, ?)",
        [(f"k{i}", f"Song {i}", f"Artist {i // PER_ARTIST}", f"Album {i // 5}", 1985 if i < N // 2 else 2015,
          f"al{i // 5}", f"artist{i // PER_ARTIST}", f"song{i}") for i in range(N)])


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("LISTENBRAINZ_USER", "someone")
    vecs = np.random.default_rng(0).normal(size=(N, 8)).astype(np.float32)   # the sound says nothing here
    keys = [f"k{i}" for i in range(N)]
    monkeypatch.setattr(audio, "_emb_cache", {"pca_unit": vecs})
    monkeypatch.setattr(audio, "_embeddings", lambda: (keys, None, {k: i for i, k in enumerate(keys)}, None))
    monkeypatch.setattr(taste, "_vectors", lambda: vecs)
    affinity._cache.clear()
    taste._model.clear()
    audio._conn().close()
    conn = listening._conn()
    roon_plays._ensure(conn)
    add_tracks(conn)
    conn.commit()
    yield conn
    conn.close()
    affinity._cache.clear()
    taste._model.clear()


def listen(conn, plays):
    conn.executemany("INSERT OR IGNORE INTO listens (listened_at, artist, title, rating_key) VALUES (?, ?, ?, ?)",
                     [(int(ts), f"Artist {i // PER_ARTIST}", f"Song {i}", f"k{i}") for ts, i in plays])
    conn.commit()


def fan_of(first, last, days=250, per_day=6, seed=1):
    """Plays only artists first..last, a different song nearly every time."""
    rng = random.Random(seed)
    return [(NOW - d * DAY - rng.randrange(DAY), rng.randrange(first * PER_ARTIST, last * PER_ARTIST))
            for d in range(days) for _ in range(per_day)]


def test_learns_your_artists_where_sound_says_nothing(world):
    listen(world, fan_of(0, 40))
    out = affinity.train(NOW)
    assert out["info"]["check"]["recall"] > out["info"]["check_sound_only"]["recall"]
    assert out["info"]["check"]["auc"] > 0.8
    best = np.argsort(-out["score"])[:300]
    assert np.mean(best < 40 * PER_ARTIST) > 0.9


def test_features_know_nothing_of_the_future(world):
    listen(world, fan_of(0, 40))
    vecs = taste._vectors()
    lib = affinity._library(audio._embeddings()[0])
    plays = [(ts, int(rk[1:])) for ts, rk, *_ in listening.history(0, NOW)]
    times, rows = np.array([p[0] for p in plays], float), np.array([p[1] for p in plays])
    cut = NOW - 60 * DAY
    known = times <= cut
    full = affinity.features(cut, lib, vecs, times, rows, np.array([NOW - DAY]), np.array([3]))
    then = affinity.features(cut, lib, vecs, times[known], rows[known])
    for name in affinity.FEATURES:
        assert np.allclose(full[name], then[name], atol=1e-4), name


def test_follows_a_changed_taste_by_itself(world):
    old = [(ts - 200 * DAY, i) for ts, i in fan_of(0, 40, days=300)]
    listen(world, old + fan_of(100, 140, days=190, seed=2))
    score = affinity.train(NOW)["score"]
    artist = np.arange(N) // PER_ARTIST
    assert score[(artist >= 100) & (artist < 140)].mean() > score[artist < 40].mean() + 0.5


def test_an_artist_you_skip_sinks_but_one_skip_of_a_favourite_does_not_count(world):
    listen(world, fan_of(0, 40))
    lib = affinity._library(audio._embeddings()[0])
    times, rows = np.array([NOW - DAY] * 6, float), np.array([0, 1, 2, 3, 4, 5])          # artist 0: six plays
    skip_times, skip_rows = np.array([NOW - DAY] * 4, float), np.array([6, 750, 751, 752])  # once 0, three times 50
    p = affinity._skip_penalty(NOW, lib, times, rows, skip_times, skip_rows)
    assert p[7] == 0 and p[755] < -0.2 and p[750] < p[755]


def test_too_little_history_gives_nothing(world):
    listen(world, fan_of(0, 40, days=10, per_day=3))
    assert affinity.train(NOW) is None


def test_the_taste_model_takes_it_over_and_ranks_every_track(world, monkeypatch):
    shift = int(time.time()) - NOW
    listen(world, [(ts + shift, i) for ts, i in fan_of(0, 40)])
    monkeypatch.setattr(taste, "_vector_sig", lambda: "test|1")
    places, info = taste.ranks()
    assert info["taste_model"] == "learned" and len(places) == N
    assert min(places.values()) == 0.0 and max(places.values()) == 1.0
    mine = np.mean([places[f"k{i}"] for i in range(40 * PER_ARTIST)])
    assert mine > 0.8
    status = taste.status()
    assert status["check"]["recall"] > status["check_sound_only"]["recall"] and status["weights"]
    taste._model.clear()                                       # a restart: read back, not trained again
    monkeypatch.setattr(taste, "train", lambda now=None: pytest.fail("trained again"))
    assert taste.ranks()[0]["k0"] == pytest.approx(places["k0"], abs=1e-5)
    monkeypatch.setattr(taste, "MODEL_VERSION", "other")       # another version of the model: not used
    taste._model.clear()
    with pytest.raises(pytest.fail.Exception):
        taste.ranks()


def test_falls_back_to_sound_when_it_does_not_win(world, monkeypatch):
    listen(world, fan_of(0, 40))
    monkeypatch.setattr(affinity, "check", lambda *a: {"auc": 0.7, "recall": 0.1, "recall_new": 0.1})
    out = affinity.train(NOW)
    assert out["score"] is None and out["info"]["check"]["recall"] == 0.1


def test_a_scrobbled_roon_play_counts_once(world):
    now = int(time.time())
    listen(world, [(now - 1000, 5)])
    world.execute("INSERT INTO roon_plays VALUES (?, 'Kitchen', 'Artist 0', 'Song 5', '', 200, 200, 'completed', 'k5')",
                  (now - 1100,))
    world.commit()
    assert taste._examples()[0]["k5"] == 1


def test_albums_played_in_roon_are_not_unplayed(world):
    listen(world, [(NOW - DAY * d, i) for d in range(4) for i in range(5)])   # album al0, four times
    level = library_cache.get_album_familiarity(["al0", "al1"])
    assert level["al0"]["level"] == "well-loved" and level["al0"]["last_viewed_at"].startswith("20")
    assert level["al1"] == {"level": "unplayed", "last_viewed_at": None}
