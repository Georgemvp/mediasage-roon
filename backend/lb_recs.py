"""Fork addition: what ListenBrainz thinks you would like, as a small bonus in the pool.

ListenBrainz computes two things per user that MediaSage can use:

* collaborative-filtering recommendations (`/1/cf/recommendation/user/<user>/recording`, up to 1000 recordings
  with a score, refreshed by ListenBrainz every few days): music listeners like you play;
* the weekly "Weekly Exploration" playlist: recordings you have *not* played yet but probably like.

Both arrive as MusicBrainz recording ids. They are matched to the library the same way listens are (analyzer MBIDs
first, then artist + title for playlist entries) and kept in the library cache database, refreshed once a day.

The bonus only goes to tracks that already fit the request (score > 0): a recommendation should tip the balance
between tracks that suit the moment, not pull a rock track into a quiet evening.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from backend import library_cache, listening

logger = logging.getLogger(__name__)

REFRESH_S = 24 * 3600
CF_COUNT = 1000
CF_BONUS = 0.85          # strong enough to matter against rank_pool's tie-break jitter
EXPLORE_BONUS = 1.1      # Weekly Exploration: new to you and picked for you
_lock = threading.Lock()


_ensured_dbs: set[str] = set()


def _ensure(conn) -> None:
    key = str(library_cache.DB_PATH)
    if key in _ensured_dbs:
        return
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS lb_recommendations (
            rating_key TEXT NOT NULL,
            source TEXT NOT NULL,
            score REAL NOT NULL,
            PRIMARY KEY (rating_key, source)
        );
        CREATE TABLE IF NOT EXISTS lb_recommendations_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            fetched_at REAL,
            cf_total INTEGER, cf_matched INTEGER,
            explore_title TEXT, explore_total INTEGER, explore_matched INTEGER,
            error TEXT
        );
    """)
    _ensured_dbs.add(key)


def _conn():
    conn = library_cache.ensure_db_initialized()
    _ensure(conn)
    return conn


def _parse_reset_in(header_val: str | None, default: float = 5.0) -> float:
    try:
        return max(1.0, min(60.0, float(header_val)))
    except (TypeError, ValueError):
        return default


def _get(client: httpx.Client, path: str, **params) -> dict[str, Any]:
    for attempt in range(3):
        try:
            r = client.get(f"{listening.API}{path}", params=params)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == 2:
                raise
            time.sleep(min(10.0, (2 ** attempt) * 1.5))
            continue
        if r.status_code == 204:          # no recommendations computed (yet)
            return {}
        if r.status_code == 429 and attempt < 2:
            time.sleep(_parse_reset_in(r.headers.get("X-RateLimit-Reset-In"), 10.0))
            continue
        if r.status_code >= 500 and attempt < 2:
            time.sleep(min(10.0, (2 ** attempt) * 1.5))
            continue
        r.raise_for_status()
        try:
            rem = float(r.headers.get("X-RateLimit-Remaining") or 10)
        except (TypeError, ValueError):
            rem = 10.0
        if rem <= 1:
            time.sleep(_parse_reset_in(r.headers.get("X-RateLimit-Reset-In"), 5.0))
        try:
            return r.json()
        except ValueError:
            if attempt == 2:
                raise
            time.sleep(min(10.0, (2 ** attempt) * 1.5))
    return {}


METADATA_BATCH = 25     # 100 ids per request gave 502s


def _names(client: httpx.Client, mbids: list[str]) -> dict[str, tuple[str, str]]:
    """mbid -> (artist, title) via ListenBrainz' metadata lookup: only ~20% of the library carries an MBID, so the
    recommendations mostly have to be matched by name."""
    out: dict[str, tuple[str, str]] = {}
    for i in range(0, len(mbids), METADATA_BATCH):
        chunk = mbids[i:i + METADATA_BATCH]
        try:
            data = _get(client, "/metadata/recording/", recording_mbids=",".join(chunk), inc="artist")
        except httpx.HTTPError as e:   # a lost batch only means fewer matches
            logger.info("ListenBrainz metadata lookup skipped a batch: %s", e)
            continue
        for mbid, meta in data.items():
            artist = ((meta or {}).get("artist") or {}).get("name") or ""
            title = ((meta or {}).get("recording") or {}).get("name") or ""
            if title:
                out[mbid] = (artist, title)
    return out


def _mbid_from(identifier: Any) -> str | None:
    if isinstance(identifier, list):
        identifier = identifier[0] if identifier else None
    if not isinstance(identifier, str):
        return None
    return identifier.rstrip("/").rsplit("/", 1)[-1] or None


def fetch(client: httpx.Client | None = None) -> dict[str, Any]:
    """Both lists from ListenBrainz: {"cf": [(mbid, score, artist, title)], "explore": [(mbid, artist, title)],
    "explore_title"}."""
    own = client is None
    client = client or httpx.Client(timeout=30, headers={"User-Agent": "MediaSage"})
    try:
        cf_data = _get(client, f"/cf/recommendation/user/{listening.user()}/recording", count=CF_COUNT)
        cf_raw = [(m["recording_mbid"], float(m.get("score") or 0)) for m in
                  (cf_data.get("payload") or {}).get("mbids", []) if m.get("recording_mbid")]
        names = _names(client, [mbid for mbid, _ in cf_raw])
        cf = [(mbid, score, *names.get(mbid, ("", ""))) for mbid, score in cf_raw]
        explore: list[tuple[str | None, str, str]] = []
        title = None
        made = _get(client, f"/user/{listening.user()}/playlists/createdfor", count=25)
        for item in made.get("playlists", []):
            pl = item.get("playlist") or {}
            meta = ((pl.get("extension") or {}).get("https://musicbrainz.org/doc/jspf#playlist") or {})
            patch = ((meta.get("additional_metadata") or {}).get("algorithm_metadata") or {}).get("source_patch")
            if patch != "weekly-exploration":
                continue
            title = pl.get("title")
            full = _get(client, f"/playlist/{_mbid_from(pl.get('identifier'))}").get("playlist") or {}
            explore = [(_mbid_from(t.get("identifier")), t.get("creator") or "", t.get("title") or "")
                       for t in full.get("track", [])]
            break   # newest first
        return {"cf": cf, "explore": explore, "explore_title": title}
    finally:
        if own:
            client.close()


def refresh(force: bool = False, data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fetch and match, at most once per REFRESH_S. Never raises."""
    if not listening.enabled():
        return {"success": False, "error": "LISTENBRAINZ_USER is not set"}
    if not _lock.acquire(blocking=False):
        return {"success": True, "skipped": True}
    try:
        conn = _conn()
        try:
            row = conn.execute("SELECT fetched_at FROM lb_recommendations_state WHERE id = 1").fetchone()
        finally:
            conn.close()
        if not force and data is None and row and row[0] and time.time() - row[0] < REFRESH_S:
            return {"success": True, "skipped": True}
        data = data if data is not None else fetch()
        conn = _conn()
        try:
            index = listening._library_index(conn)
            top = max((rec[1] for rec in data["cf"]), default=1.0) or 1.0
            rows: dict[tuple[str, str], float] = {}
            for mbid, score, artist, title in data["cf"]:
                rk = listening.match_key(index, artist, title, mbid)
                if rk:
                    rows[(rk, "cf")] = max(rows.get((rk, "cf"), 0.0), score / top)
            for mbid, artist, title in data["explore"]:
                rk = listening.match_key(index, artist, title, mbid)
                if rk:
                    rows[(rk, "explore")] = 1.0
            conn.execute("DELETE FROM lb_recommendations")
            conn.executemany("INSERT INTO lb_recommendations VALUES (?, ?, ?)",
                             [(rk, src, s) for (rk, src), s in rows.items()])
            cf_matched = sum(1 for (_, src) in rows if src == "cf")
            ex_matched = sum(1 for (_, src) in rows if src == "explore")
            conn.execute("INSERT OR REPLACE INTO lb_recommendations_state VALUES (1, ?, ?, ?, ?, ?, ?, NULL)",
                         (time.time(), len(data["cf"]), cf_matched, data.get("explore_title"),
                          len(data["explore"]), ex_matched))
            conn.commit()
        finally:
            conn.close()
        logger.info("ListenBrainz recommendations: %d/%d matched, Weekly Exploration %d/%d in the library",
                    cf_matched, len(data["cf"]), ex_matched, len(data["explore"]))
        return {"success": True, "cf": cf_matched, "explore": ex_matched}
    except Exception as e:
        logger.warning("ListenBrainz recommendations failed: %s", e)
        try:
            conn = _conn()
            try:
                conn.execute("INSERT OR IGNORE INTO lb_recommendations_state (id) VALUES (1)")
                conn.execute("UPDATE lb_recommendations_state SET error = ?, fetched_at = ? WHERE id = 1",
                             (str(e)[:300], time.time() - REFRESH_S + 3600))   # retry in an hour
                conn.commit()
            finally:
                conn.close()
        except Exception:
            pass
        return {"success": False, "error": str(e)}
    finally:
        _lock.release()


def has_fetched() -> bool:
    conn = _conn()
    try:
        row = conn.execute("SELECT fetched_at FROM lb_recommendations_state WHERE id = 1").fetchone()
        return bool(row and row[0])
    finally:
        conn.close()


def bonuses() -> dict[str, float]:
    """rating_key -> bonus. A track in both lists gets both."""
    conn = _conn()
    try:
        out: dict[str, float] = {}
        for rk, source, score in conn.execute("SELECT rating_key, source, score FROM lb_recommendations"):
            out[rk] = out.get(rk, 0.0) + (EXPLORE_BONUS if source == "explore" else CF_BONUS * score)
        return out
    finally:
        conn.close()


def status() -> dict[str, Any]:
    conn = _conn()
    try:
        row = conn.execute("SELECT * FROM lb_recommendations_state WHERE id = 1").fetchone()
    finally:
        conn.close()
    if not row:
        return {"fetched": False}
    keys = ("fetched_at", "cf_total", "cf_matched", "explore_title", "explore_total", "explore_matched", "error")
    return dict(zip(keys, tuple(row)[1:]))
