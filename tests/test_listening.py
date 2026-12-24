"""Fork addition: ListenBrainz feedback (backend/listening.py)."""

import time
from datetime import datetime, timezone

import pytest

from backend import library_cache, listening


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("LISTENBRAINZ_USER", "someone")
    monkeypatch.setattr(listening, "_last_sync", 0.0)
    monkeypatch.setattr(listening, "backfill_in_background", lambda: None)   # tested on its own below


def library(*tracks):
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album) VALUES (?,?,?,?)", tracks)
    conn.commit()
    conn.close()


def listens(*rows):
    """rows: (seconds ago, rating_key, duration_s)"""
    now = int(time.time())
    conn = listening._conn()
    conn.executemany("INSERT INTO listens (listened_at, artist, title, duration_ms, rating_key) VALUES (?, ?, ?, ?, ?)",
                     [(now - ago, f"Artist {k}", f"T{k}", d * 1000, k) for ago, k, d in rows])
    conn.commit()
    conn.close()


class FakeResponse:
    status_code = 200
    headers: dict = {}

    def __init__(self, listens):
        self._listens = listens

    def raise_for_status(self):
        pass

    def json(self):
        return {"payload": {"listens": self._listens}}


def test_sync_stores_and_matches_listens(monkeypatch):
    library(("1", "Lonestar", "Norah Jones", "Come Away"), ("2", "Do It Good", "Bill Withers", "Menagerie"))
    now = int(time.time())
    pages = [[
        {"listened_at": now - 100, "track_metadata": {"artist_name": "Bill Withers", "track_name": "Do It Good",
                                                      "additional_info": {"duration_ms": 200000}}},
        {"listened_at": now - 400, "track_metadata": {"artist_name": "Norah Jones",
                                                      "track_name": "Lonestar (Remastered)"}},
        {"listened_at": now - 700, "track_metadata": {"artist_name": "Unknown", "track_name": "Nope"}},
    ], []]
    calls = []

    def fake_get(self, url, params=None):
        calls.append(params)
        return FakeResponse(pages[len(calls) - 1] if len(calls) <= len(pages) else [])

    monkeypatch.setattr("httpx.Client.get", fake_get)
    result = listening.sync(force=True)
    assert result["success"] and result["new"] == 3
    st = listening.status()
    assert st["listens"] == 3 and st["matched"] == 2
    # Second sync only asks for what is newer
    pages[:] = [[{"listened_at": now - 100, "track_metadata": {"artist_name": "Bill Withers",
                                                                "track_name": "Do It Good"}}]]
    calls.clear()
    assert listening.sync(force=True)["new"] == 0


def test_sync_without_user_does_nothing(monkeypatch):
    monkeypatch.delenv("LISTENBRAINZ_USER")
    assert not listening.sync(force=True)["success"]
    assert listening.feedback() == ({}, set())


def test_report_finds_heard_and_passed_over_tracks():
    keys = ["a", "b", "c", "d", "e", "f"]
    # In order: a, b, (c passed over), d, e cut short (next after 30 s of 200), f
    listens((1000, "a", 200), (800, "b", 200), (600, "d", 200), (400, "e", 200), (370, "f", 200))
    since = datetime.fromtimestamp(time.time() - 2000, timezone.utc)
    report = listening.playlist_report(keys, since)
    assert report["heard"] == 5 and report["in_order"]
    assert set(report["skipped_keys"]) == {"c", "e"}


def test_report_on_shuffle_does_not_guess_skips():
    keys = ["a", "b", "c", "d", "e", "f"]
    listens((1000, "f", 200), (800, "a", 200), (600, "e", 200), (400, "b", 200))
    report = listening.playlist_report(keys, datetime.fromtimestamp(time.time() - 2000, timezone.utc))
    assert report["heard"] == 4 and not report["in_order"] and report["skipped"] == 0


def test_feedback_leaves_out_recent_and_often_skipped():
    listens((20 * 86400, "old", 200), (20 * 86400 + 500, "old", 200), (3600, "recent", 200), (10 * 86400, "lately", 200))
    listening.record_report("s1", "2026-01-01", {"skipped_keys": ["bad"], "heard": 1})
    listening.record_report("s1", "2026-01-02", {"skipped_keys": ["bad"], "heard": 1})
    scores, leave_out = listening.feedback()
    assert scores["old"] > 0 and scores["bad"] < 0
    assert {"recent", "lately", "bad"} <= leave_out and "old" not in leave_out
    assert listening.previous_reports()["s1"] == {"heard": 1}


def test_moment_artists(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    now = int(time.time())
    conn = listening._conn()
    friday_evening = datetime(2026, 12, 18, 20, 0, tzinfo=timezone.utc)
    base = int(friday_evening.timestamp())
    if base > now:
        base -= 7 * 86400
    conn.executemany("INSERT INTO listens (listened_at, artist, title, duration_ms, rating_key) VALUES (?, ?, ?, ?, ?)",
                     [(base + i * 240, "Otis Redding", f"T{i}", 200000, None) for i in range(4)]
                     + [(base + 2000, "Rare", "X", 200000, None)])
    conn.commit()
    conn.close()
    assert listening.moment_artists(4, "avond") == ["Otis Redding"]
    assert listening.moment_artists(5, "ochtend") == []


def test_fetch_retries_a_broken_body(monkeypatch):
    from unittest.mock import MagicMock

    from backend import listening

    monkeypatch.setattr(listening.time, "sleep", lambda s: None)
    monkeypatch.setenv("LISTENBRAINZ_USER", "u")
    bad, good = MagicMock(status_code=200, headers={}), MagicMock(status_code=200, headers={})
    bad.json.side_effect = ValueError("Expecting value")
    good.json.return_value = {"payload": {"listens": [{"listened_at": 1}]}}
    client = MagicMock()
    client.get.side_effect = [bad, good]
    assert listening._fetch(None, client) == [{"listened_at": 1}]

    error, good2 = MagicMock(status_code=500, headers={}), MagicMock(status_code=200, headers={})
    good2.json.return_value = {"payload": {"listens": []}}
    client.get.side_effect = [error, good2]
    assert listening._fetch(None, client) == []
    error.raise_for_status.assert_not_called()


def test_backfill_fetches_the_history_before_the_oldest_listen(monkeypatch):
    library(("1", "Lonestar", "Norah Jones", "Come Away"))
    listens((100, "1", 200))
    now = int(time.time())
    old = [{"listened_at": now - 86400 * 3000 - i, "track_metadata": {"artist_name": "Norah Jones", "track_name": "Lonestar"}}
           for i in range(3)]
    asked = []

    def fake_get(self, url, params=None):
        asked.append(params)
        return FakeResponse(old if len(asked) == 1 else [])

    monkeypatch.setattr("httpx.Client.get", fake_get)
    result = listening.backfill()
    assert result["success"] and result["new"] == 3 and result["done"]
    assert asked[0] == {"count": 1000, "max_ts": now - 100} and asked[1]["max_ts"] == now - 86400 * 3000 - 2
    assert listening.status()["listens"] == 4
    assert listening.backfill()["skipped"] == "done"          # reached the first listen: never again
    # Old plays do not count as "played lately" for the per-track bonus
    scores, _ = listening.feedback()
    assert scores.get("1", 0) == pytest.approx(listening.PLAYED_BONUS)
