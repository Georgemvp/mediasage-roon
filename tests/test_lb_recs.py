"""Fork addition: ListenBrainz recommendations as a pool bonus (backend/lb_recs.py)."""

import pytest

from backend import lb_recs, library_cache


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("LISTENBRAINZ_USER", "someone")
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album) VALUES (?,?,?,?)", [
        ("1", "Sultans of Swing", "Dire Straits", "Dire Straits"),
        ("2", "Walk of Life", "Dire Straits", "Brothers in Arms"),
        ("3", "Teardrop", "Massive Attack", "Mezzanine"),
    ])
    conn.commit()
    conn.close()


DATA = {
    "cf": [("mb-a", 2.0, "Dire Straits", "Sultans of Swing"), ("mb-b", 1.0, "Dire Straits", "Walk of Life (Remastered)"),
           ("mb-c", 1.5, "Nobody", "Not here")],
    "explore": [("mb-d", "Massive Attack", "Teardrop"), ("mb-e", "Nobody", "Missing")],
    "explore_title": "Weekly Exploration for someone",
}


def test_refresh_matches_by_name_and_scores_bonuses():
    result = lb_recs.refresh(data=DATA)
    assert result == {"success": True, "cf": 2, "explore": 1}
    bonus = lb_recs.bonuses()
    assert bonus["1"] == pytest.approx(lb_recs.CF_BONUS)            # best score -> full bonus
    assert bonus["2"] == pytest.approx(lb_recs.CF_BONUS * 0.5)
    assert bonus["3"] == pytest.approx(lb_recs.EXPLORE_BONUS)
    status = lb_recs.status()
    assert status["cf_total"] == 3 and status["cf_matched"] == 2 and status["explore_matched"] == 1


def test_refresh_waits_a_day_unless_forced(monkeypatch):
    lb_recs.refresh(data=DATA)
    monkeypatch.setattr(lb_recs, "fetch", lambda: pytest.fail("fetched again within a day"))
    assert lb_recs.refresh()["skipped"] is True


def test_refresh_failure_is_recorded_and_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("ListenBrainz down")
    monkeypatch.setattr(lb_recs, "fetch", boom)
    assert lb_recs.refresh(force=True)["success"] is False
    assert "down" in lb_recs.status()["error"]
    assert lb_recs.bonuses() == {}


def test_fetch_reads_both_lists():
    class Resp:
        def __init__(self, data, code=200):
            self._data, self.status_code, self.headers = data, code, {}

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    explore_meta = {"https://musicbrainz.org/doc/jspf#playlist": {
        "additional_metadata": {"algorithm_metadata": {"source_patch": "weekly-exploration"}}}}

    class Client:
        def get(self, url, params=None):
            if "/cf/recommendation/" in url:
                return Resp({"payload": {"mbids": [{"recording_mbid": "mb-a", "score": 1.2}]}})
            if "/metadata/recording/" in url:
                return Resp({"mb-a": {"artist": {"name": "Dire Straits"}, "recording": {"name": "Sultans of Swing"}}})
            if "/playlists/createdfor" in url:
                return Resp({"playlists": [
                    {"playlist": {"title": "Weekly Jams", "identifier": "https://listenbrainz.org/playlist/j"}},
                    {"playlist": {"title": "Weekly Exploration", "identifier": "https://listenbrainz.org/playlist/x",
                                  "extension": explore_meta}}]})
            if url.endswith("/playlist/x"):
                return Resp({"playlist": {"track": [{"identifier": ["https://musicbrainz.org/recording/mb-d"],
                                                     "creator": "Massive Attack", "title": "Teardrop"}]}})
            raise AssertionError(url)

    data = lb_recs.fetch(Client())
    assert data["cf"] == [("mb-a", 1.2, "Dire Straits", "Sultans of Swing")]
    assert data["explore"] == [("mb-d", "Massive Attack", "Teardrop")]
    assert data["explore_title"] == "Weekly Exploration"
