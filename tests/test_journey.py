"""Fork addition: a musical journey from one track to another (backend/journey.py)."""

import math

import numpy as np
import pytest

from backend import journey
from backend.models import Track


def track(key, artist=None, title=None):
    return Track(rating_key=key, title=title or f"Song {key}", artist=artist or f"Artist {key}", album="X",
                 duration_ms=1000)


def circle(n):
    """n tracks spread over a quarter circle: track 0 at angle 0, track n-1 at 90 degrees."""
    keys = [str(i) for i in range(n)]
    angles = [math.pi / 2 * i / (n - 1) for i in range(n)]
    matrix = np.array([[math.cos(a), math.sin(a), 0.0] for a in angles], dtype=np.float32)
    return keys, matrix, {k: i for i, k in enumerate(keys)}


def test_path_walks_from_start_to_end_in_order():
    vectors = circle(21)
    pool = [track(k) for k in vectors[0]]
    out = journey.path("0", "20", 6, pool, vectors=vectors)
    keys = [int(t.rating_key) for t in out]
    assert keys[0] == 0 and keys[-1] == 20 and len(keys) == 6
    assert keys == sorted(keys)                # every step is further along the way


def test_path_takes_one_track_per_artist_and_one_version_per_song():
    vectors = circle(21)
    pool = [track(k, artist="Same" if k in ("4", "5", "6") else None) for k in vectors[0]]
    pool[8] = track("8", artist="Artist 9", title="Song 9 (Live)")   # another version of track 9
    out = journey.path("0", "20", 8, pool, vectors=vectors)
    artists = [t.artist for t in out]
    assert len(artists) == len(set(artists))
    titles = {t.title for t in out}
    assert not ({"Song 9", "Song 9 (Live)"} <= titles)


def test_path_needs_analysed_endpoints():
    vectors = circle(5)
    with pytest.raises(ValueError):
        journey.path("0", "missing", 4, [track(k) for k in vectors[0]], vectors=vectors)


def test_slerp_stays_on_the_unit_sphere():
    a, b = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    mid = journey._slerp(a, b, 0.5)
    assert np.linalg.norm(mid) == pytest.approx(1.0)
    assert mid[0] == pytest.approx(mid[1])


def test_journey_stream_emits_a_playlist(monkeypatch, tmp_path):
    import json

    from backend import audio, library_cache, llm_client
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    vectors = circle(11)
    rows = [{"rating_key": k, "title": f"Song {k}", "artist": f"Artist {k}", "album": "X", "duration_ms": 1000,
             "year": 2000, "genres": [], "user_rating": None, "is_live": k == "5", "parent_rating_key": None}
            for k in vectors[0]]
    monkeypatch.setattr(library_cache, "get_tracks_by_filters", lambda **kw: rows)
    monkeypatch.setattr(library_cache, "save_result", lambda **kw: "r1")
    monkeypatch.setattr(audio, "_embeddings", lambda: (*vectors, 1.0))
    monkeypatch.setattr(audio, "features_for", lambda keys: {})
    monkeypatch.setattr(llm_client, "get_llm_client", lambda: None)
    events = []
    for chunk in journey.journey_stream("0", "10", 5):
        if chunk.startswith("event: "):
            kind, data = chunk.split("\n")[:2]
            events.append((kind[7:], json.loads(data[6:])))
    kinds = [k for k, _ in events]
    assert "error" not in kinds and kinds[-1] == "complete"
    tracks = [t for k, d in events if k == "tracks" for t in d["batch"]]
    assert [t["rating_key"] for t in tracks][0] == "0" and tracks[-1]["rating_key"] == "10" and len(tracks) == 5
    assert "5" not in [t["rating_key"] for t in tracks]          # live version left out
    assert events[-1][1]["result_id"] == "r1"
