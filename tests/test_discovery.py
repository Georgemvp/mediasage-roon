"""Fork addition: the weekly discovery mix (backend/discovery.py)."""

from collections import Counter

import numpy as np
import pytest

from backend import discovery, library_cache
from backend.models import Track


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setattr(discovery, "MIN_TRACKS", 5)


def track(key, artist="A", year=1975, genres=("Jazz",)):
    return Track(rating_key=key, title=f"T{key}", artist=artist, album="X", duration_ms=1000, year=year,
                 genres=list(genres))


def test_kmeans_separates_clear_groups():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (50, 4)), rng.normal(5, 0.1, (50, 4))]).astype(np.float32)
    labels, centroids = discovery.kmeans(x, 2)
    assert len(set(labels[:50])) == 1 and len(set(labels[50:])) == 1 and labels[0] != labels[50]
    assert centroids.shape == (2, 4)


def corners():
    """Two corners of 10 tracks: corner 0 played a lot, corner 1 hardly."""
    pool = [track(str(i)) for i in range(20)]
    assign = {str(i): 0 if i < 10 else 1 for i in range(20)}
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    played = Counter({str(i): 5 for i in range(10)})
    played["10"] = 1
    return pool, played, assign, centroids


def test_choose_takes_the_least_visited_corner_without_played_tracks():
    pool, played, assign, centroids = corners()
    corner = discovery.choose(pool, played, assign, centroids, recent=[])
    assert corner["cluster"] == 1
    assert corner["keys"] == {str(i) for i in range(11, 20)}       # "10" was played
    assert corner["visit_ratio"] < 0.1


def test_choose_skips_a_corner_used_recently():
    pool, played, assign, centroids = corners()
    for i in range(10):                    # make corner 0 big enough when unplayed
        played[str(i)] = 0
    corner = discovery.choose(pool, played, assign, centroids, recent=[np.array([0.0, 1.0])])
    assert corner["cluster"] == 0


def test_restrict_remembers_the_corner_and_describes_it(monkeypatch):
    pool, played, assign, centroids = corners()
    pool += [track("x", artist="B", year=1962, genres=("Bossa Nova",))]
    assign["x"] = 1
    monkeypatch.setattr(discovery, "clusters", lambda: (assign, centroids))
    monkeypatch.setattr(discovery.listening, "_listens",
                        lambda since: [(0, rk, 0, "a", "t") for rk, n in played.items() for _ in range(n)])
    narrowed, info, text = discovery.restrict(pool)
    assert {t.rating_key for t in narrowed} == {str(i) for i in range(11, 20)} | {"x"}
    assert info["discovery_cluster"] == 1 and "Jazz" in text and "1970s" in text
    # Next week the same corner is not chosen again
    assert discovery.restrict(pool)[1].get("discovery_cluster") != 1


def test_restrict_without_sound_data_keeps_the_pool(monkeypatch):
    monkeypatch.setattr(discovery, "clusters", lambda: None)
    pool = [track("1")]
    assert discovery.restrict(pool) == (pool, {"discovery": "no sound clusters"}, "")
