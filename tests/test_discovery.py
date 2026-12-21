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
    """Three corners of 10 tracks: 0 is what you play, 1 and 2 are rarely visited (one play each)."""
    pool = [track(str(i)) for i in range(30)]
    assign = {str(i): i // 10 for i in range(30)}
    centroids = np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32)
    played = Counter({str(i): 3 for i in range(10)})      # 30 plays in corner 0
    played["10"] = 1
    played["20"] = 1
    return pool, played, assign, centroids


def test_choose_takes_a_rarely_visited_corner_without_played_tracks():
    pool, played, assign, centroids = corners()
    corner = discovery.choose(pool, played, assign, centroids, recent=[])
    assert corner["cluster"] == 1                           # nearest to what you play
    assert corner["keys"] == {str(i) for i in range(11, 20)}       # "10" was played
    assert discovery.VISITS[0] <= corner["visit_ratio"] <= discovery.VISITS[1]


def test_never_visited_corners_are_not_a_discovery():
    pool, played, assign, centroids = corners()
    played["10"] = played["20"] = 0
    assert discovery.choose(pool, played, assign, centroids, recent=[]) is None


def test_choose_skips_a_corner_used_recently():
    pool, played, assign, centroids = corners()
    recent = [{str(i) for i in range(10, 20)}]
    corner = discovery.choose(pool, played, assign, centroids, recent=recent)
    assert corner["cluster"] == 2


def test_restrict_remembers_the_corner_and_describes_it(monkeypatch):
    pool, played, assign, centroids = corners()
    pool += [track("x", artist="B; C", year=1962, genres=("Bossa Nova",))]
    assign["x"] = 1
    monkeypatch.setattr(discovery, "clusters", lambda: (assign, centroids))
    monkeypatch.setattr(discovery.listening, "_listens",
                        lambda since: [(0, rk, 0, "a", "t") for rk, n in played.items() for _ in range(n)])
    narrowed, info, text = discovery.restrict(pool)
    assert {t.rating_key for t in narrowed} == {str(i) for i in range(11, 20)} | {"x"}
    assert info["discovery_cluster"] == 1 and "Jazz" in text and "1970s" in text and "B, A" not in text
    # Next weeks the same corner is not chosen again
    assert "Various" not in discovery.describe([track("v", artist="Various Artists")])
    assert discovery.restrict(pool)[1].get("discovery_cluster") == 2
    assert discovery.restrict(pool)[1] == {"discovery": "no corner left"}
    recent = discovery.history()
    assert len(recent) == 2 and "Jazz" in recent[1]["description"] and recent[0]["at"] >= recent[1]["at"]


def test_restrict_without_sound_data_keeps_the_pool(monkeypatch):
    monkeypatch.setattr(discovery, "clusters", lambda: None)
    pool = [track("1")]
    assert discovery.restrict(pool) == (pool, {"discovery": "no sound clusters"}, "")


def test_of_the_rarely_visited_corners_the_one_nearest_your_taste_wins():
    pool, played, assign, _ = corners()
    centroids = np.array([[1.0, 0.0], [-1.0, 0.0], [0.9, 0.44]], dtype=np.float32)   # now corner 2 is nearer
    corner = discovery.choose(pool, played, assign, centroids, recent=[])
    assert corner["cluster"] == 2 and corner["taste_closeness"] > 0.8


def test_the_weekly_request_is_a_valid_discovery_request():
    request = discovery._request({"track_count": 20})
    assert request["discovery"] is True and request["track_count"] == 20 and request["genres"] == []
