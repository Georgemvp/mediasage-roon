"""Tests for Stage 2 performance, memory, and SQLite optimizations."""

import time
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from backend import audio, discovery, library_cache


def test_discovery_kmeans_handles_empty_clusters_and_is_fast():
    rng = np.random.default_rng(42)
    x = rng.normal(0, 1, (5000, 64)).astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    t0 = time.monotonic()
    labels, centroids = discovery.kmeans(x, 24, iterations=10, seed=3, spherical=True)
    elapsed = time.monotonic() - t0
    assert labels.shape == (5000,)
    assert centroids.shape == (24, 64)
    assert elapsed < 3.0


def test_audio_reduced_eigh_and_pca_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "aud.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    audio._emb_cache.clear()
    rng = np.random.default_rng(7)
    raw = rng.normal(0, 1, (600, 64)).astype(np.float32)
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-9)
    conn = library_cache.ensure_db_initialized()
    audio._ensure(conn)
    conn.executemany(
        "INSERT INTO audio_features (rating_key, embedding) VALUES (?, ?)",
        [(str(i), raw[i].astype("<f4").tobytes()) for i in range(600)],
    )
    conn.commit()
    conn.close()
    red = audio._reduced()
    unit = audio._pca_unit()
    assert red is not None and red.shape == (600, 64)
    assert unit is not None and unit.shape == (600, 64)
    norms = np.linalg.norm(unit, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_library_cache_match_track_key_and_track_genres(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "lc.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    conn = library_cache.ensure_db_initialized()
    conn.executemany(
        "INSERT INTO tracks (rating_key, title, artist, album, year, genres, is_live, parent_rating_key) "
        "VALUES (?, ?, ?, ?, ?, ?, 0, 'alb1')",
        [
            ("1", "Teardrop (Remastered)", "Massive Attack", "Mezzanine", 1998, '["Trip-Hop", "Electronic"]'),
            ("2", "Pink Moon", "Nick Drake", "Pink Moon", 1972, '["Folk"]'),
        ],
    )
    conn.commit()
    conn.close()
    res = library_cache.backfill_indexes()
    assert res["norm_updated"] == 2
    assert res["genres_added"] == 3
    hit = library_cache.match_track_key("Massive Attack", "Teardrop")
    assert hit == {"rating_key": "1", "album_key": "alb1"}
    filtered = library_cache.get_tracks_by_filters(genres=["Folk"])
    assert [t["rating_key"] for t in filtered] == ["2"]
    stats = library_cache.get_cached_genre_decade_stats()
    assert any(g["name"] == "Trip-Hop" and g["count"] == 1 for g in stats["genres"])


def test_livez_and_art_cache_headers():
    from backend import main as main_mod

    main_mod._art_cache.clear()
    client = TestClient(main_mod.app)
    r = client.get("/api/livez")
    assert r.status_code == 200 and r.json() == {"status": "ok"}

    mock_plex = MagicMock()
    mock_plex.is_connected.return_value = True
    mock_plex.get_thumb_path.return_value = "/library/metadata/1/thumb"
    mock_http = MagicMock()

    async def fake_get(url, headers=None):
        resp = MagicMock(status_code=200, content=b"JPEGDATA", headers={"content-type": "image/jpeg"})
        return resp

    mock_http.get = fake_get
    with patch.object(main_mod, "get_plex_client", return_value=mock_plex), \
            patch.object(main_mod, "_get_art_proxy_client", return_value=mock_http):
        res1 = client.get("/api/art/123")
        assert res1.status_code == 200
        assert res1.headers.get("cache-control") == "public, max-age=86400"
        etag = res1.headers.get("etag")
        assert etag
        res2 = client.get("/api/art/123", headers={"If-None-Match": etag})
        assert res2.status_code == 304
