"""Fork addition: learn from what is actually played (ListenBrainz).

Roon (and most players) can scrobble to ListenBrainz. With LISTENBRAINZ_USER set, this module keeps a
local copy of the listens, matched to library tracks, and turns it into feedback:

- per generated playlist: which tracks were heard and which were skipped. A scrobble only exists once a
  track played for a while, so a track that was passed over while the playlist played in order (an earlier
  and a later track were heard, this one not) counts as skipped; so does a track cut off before half way;
- per track: plays and skips, which nudge the candidate pool (often skipped -> left out, often played ->
  a small bonus) - tracks played in the last days are left out so a playlist stays fresh;
- per moment: the artists played most on, say, Friday evenings, as a hint for that moment's playlist.

Optional and silent: without a user name, or when ListenBrainz is unreachable, nothing changes.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from backend import audio, library_cache

logger = logging.getLogger(__name__)

API = "https://api.listenbrainz.org/1"
FIRST_SYNC_DAYS = 180
SYNC_EVERY_S = 10 * 60
MAX_PAGES = 40
RECENT_DAYS = 14         # tracks played this recently stay out of new playlists (was 3: the same songs kept coming back)
SKIP_CUT = 0.5           # next track started before this share of the duration -> cut off

_lock = threading.Lock()
_last_sync = 0.0


def user() -> str:
    return (os.environ.get("LISTENBRAINZ_USER") or "").strip()


def enabled() -> bool:
    return bool(user())


def _tz() -> ZoneInfo:
    try:
        return ZoneInfo(os.environ.get("TZ") or "UTC")
    except Exception:
        return ZoneInfo("UTC")


# =============================================================================
# Storage
# =============================================================================


def _ensure(conn) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS listens (
            listened_at INTEGER NOT NULL,
            artist TEXT NOT NULL,
            title TEXT NOT NULL,
            duration_ms INTEGER,
            rating_key TEXT,
            PRIMARY KEY (listened_at, artist, title)
        );
        CREATE INDEX IF NOT EXISTS idx_listens_key ON listens(rating_key);
        CREATE TABLE IF NOT EXISTS track_skips (
            rating_key TEXT NOT NULL,
            schedule_id TEXT NOT NULL,
            playlist_since TEXT NOT NULL,
            PRIMARY KEY (rating_key, schedule_id, playlist_since)
        );
        CREATE TABLE IF NOT EXISTS schedule_listening (
            schedule_id TEXT PRIMARY KEY,
            report TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS track_bans (
            rating_key TEXT NOT NULL,
            schedule_id TEXT NOT NULL,
            banned_at TEXT NOT NULL,
            PRIMARY KEY (rating_key, schedule_id)
        );
        CREATE TABLE IF NOT EXISTS listen_sync (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            synced_at TEXT, newest INTEGER, total INTEGER, error TEXT
        );
    """)


_ensured_dbs: set[str] = set()


def _conn():
    conn = library_cache.ensure_db_initialized()
    key = str(library_cache.DB_PATH)
    if key not in _ensured_dbs:
        _ensure(conn)
        if "mbid" not in {row[1] for row in conn.execute("PRAGMA table_info(listens)")}:
            conn.execute("ALTER TABLE listens ADD COLUMN mbid TEXT")
        if "backfill_done" not in {row[1] for row in conn.execute("PRAGMA table_info(listen_sync)")}:
            conn.execute("ALTER TABLE listen_sync ADD COLUMN backfill_done INTEGER")
        _ensured_dbs.add(key)
    return conn


# =============================================================================
# Syncing
# =============================================================================


def _parse_reset_in(header_val: str | None, default: float = 5.0) -> float:
    try:
        return max(1.0, min(60.0, float(header_val)))
    except (TypeError, ValueError):
        return default


def _fetch(max_ts: int | None, client: httpx.Client, count: int = 100) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"count": count}
    if max_ts:
        params["max_ts"] = max_ts
    for attempt in range(3):
        try:
            r = client.get(f"{API}/user/{user()}/listens", params=params)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == 2:
                raise
            time.sleep(min(10.0, (2 ** attempt) * 1.5))
            continue
        if r.status_code == 429 and attempt < 2:  # rate limited (a first sync reads many pages)
            time.sleep(_parse_reset_in(r.headers.get("X-RateLimit-Reset-In"), 10.0))
            continue
        if r.status_code >= 500 and attempt < 2:  # ListenBrainz has short hiccups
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
            return r.json().get("payload", {}).get("listens", [])
        except ValueError:  # now and then a 200 arrives with an empty or cut-off body
            if attempt == 2:
                raise
            time.sleep(min(10.0, (2 ** attempt) * 1.5))
    return []


def _library_index(conn) -> dict[Any, Any]:
    """Lookups for matching a listen to a library track: by artist + title, by title alone (with the artists
    that have it), and by MusicBrainz recording id (from the analyzer, see audio.py)."""
    index: dict[Any, Any] = {}
    by_title: dict[str, list[tuple[str, str]]] = {}
    for rk, artist, title in conn.execute("SELECT rating_key, artist, title FROM tracks"):
        t = audio.norm_title(title)
        index.setdefault((audio.norm_artist(artist), t), rk)
        index.setdefault((audio.primary_artist(artist), t), rk)
        by_title.setdefault(t, []).append((audio.norm_artist(artist), rk))
    index["_title"] = by_title
    try:
        index["_mbid"] = {m: rk for rk, m in conn.execute(
            "SELECT rating_key, mbid FROM audio_features WHERE mbid IS NOT NULL")}
    except sqlite3.Error:
        index["_mbid"] = {}
    return index


def match_key(index: dict[Any, Any], artist: str, title: str, mbid: str | None = None) -> str | None:
    if mbid and mbid in index.get("_mbid", {}):
        return index["_mbid"][mbid]
    t = audio.norm_title(title)
    found = index.get((audio.norm_artist(artist), t)) or index.get((audio.primary_artist(artist), t))
    if found or not t:
        return found
    # Same title, artist written differently ("The Weeknd" / "Weeknd", "Beyoncé" / "Beyonce & Jay-Z"):
    # accept when one artist name contains the other and only one library track fits
    a = audio.norm_artist(artist)
    fits = [rk for lib_artist, rk in index.get("_title", {}).get(t, [])
            if a and lib_artist and (a in lib_artist or lib_artist in a)]
    return fits[0] if len(fits) == 1 else None


def sync(force: bool = False) -> dict[str, Any]:
    """Fetch new listens (all of the last FIRST_SYNC_DAYS the first time). Never raises."""
    global _last_sync
    if not enabled():
        return {"success": False, "error": "LISTENBRAINZ_USER is not set"}
    if not force and time.time() - _last_sync < SYNC_EVERY_S:
        return {"success": True, "skipped": True}
    if not _lock.acquire(blocking=False):
        return {"success": True, "skipped": True}
    try:
        _last_sync = time.time()
        conn = _conn()
        try:
            row = conn.execute("SELECT newest FROM listen_sync WHERE id = 1").fetchone()
        finally:
            conn.close()
        newest = row[0] if row and row[0] else 0
        floor = newest or int(time.time()) - FIRST_SYNC_DAYS * 86400
        got: list[tuple] = []
        max_ts = None
        with httpx.Client(timeout=20, headers={"User-Agent": "MediaSage"}) as client:
            for _ in range(MAX_PAGES):
                page = _fetch(max_ts, client)
                if not page:
                    break
                for listen in page:
                    ts = listen.get("listened_at") or 0
                    meta = listen.get("track_metadata") or {}
                    if ts <= floor:
                        continue
                    info = meta.get("additional_info") or {}
                    mbid = (meta.get("mbid_mapping") or {}).get("recording_mbid") or info.get("recording_mbid")
                    got.append((ts, meta.get("artist_name") or "", meta.get("track_name") or "",
                                info.get("duration_ms") or ((info.get("duration") or 0) * 1000) or None, mbid))
                max_ts = page[-1].get("listened_at")
                if not max_ts or max_ts <= floor:
                    break
        conn = _conn()
        try:
            index = _library_index(conn)
            conn.executemany(
                "INSERT OR IGNORE INTO listens (listened_at, artist, title, duration_ms, rating_key, mbid) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(ts, a, t, d, match_key(index, a, t, m), m) for ts, a, t, d, m in got],
            )
            total = conn.execute("SELECT COUNT(*) FROM listens").fetchone()[0]
            top = conn.execute("SELECT MAX(listened_at) FROM listens").fetchone()[0] or newest
            conn.execute("INSERT INTO listen_sync (id, synced_at, newest, total, error) VALUES (1, ?, ?, ?, NULL) "
                         "ON CONFLICT(id) DO UPDATE SET synced_at = excluded.synced_at, newest = excluded.newest, "
                         "total = excluded.total, error = NULL",
                         (datetime.now(timezone.utc).isoformat(), top, total))
            conn.commit()
        finally:
            conn.close()
        if got:
            logger.info("ListenBrainz: %d new listens (%d stored)", len(got), total)
        backfill_in_background()
        return {"success": True, "new": len(got), "total": total}
    except Exception as e:
        logger.warning("ListenBrainz sync failed: %s", e)
        try:
            conn = _conn()
            try:
                conn.execute("INSERT OR IGNORE INTO listen_sync (id) VALUES (1)")
                conn.execute("UPDATE listen_sync SET error = ? WHERE id = 1", (str(e)[:300],))
                conn.commit()
            finally:
                conn.close()
        except Exception:
            pass
        return {"success": False, "error": str(e)}
    finally:
        _lock.release()


def _rows(page: list[dict[str, Any]]) -> list[tuple]:
    """(listened_at, artist, title, duration_ms, mbid) per ListenBrainz listen."""
    out = []
    for listen in page:
        meta = listen.get("track_metadata") or {}
        info = meta.get("additional_info") or {}
        mbid = (meta.get("mbid_mapping") or {}).get("recording_mbid") or info.get("recording_mbid")
        out.append((listen.get("listened_at") or 0, meta.get("artist_name") or "", meta.get("track_name") or "",
                    info.get("duration_ms") or ((info.get("duration") or 0) * 1000) or None, mbid))
    return out


BACKFILL_PAGES = 120     # x 1000 listens per run; ListenBrainz held 49,000 (back to 2013) on 2026-12-21
_backfill_lock = threading.Lock()


def backfill(pages: int = BACKFILL_PAGES) -> dict[str, Any]:
    """Fetch the history before the oldest stored listen, back to the first one (the first sync only took
    FIRST_SYNC_DAYS). For the taste model (backend/taste.py), which learns more from years than from months.
    Remembers when it reached the start. Never raises."""
    if not enabled():
        return {"success": False, "error": "LISTENBRAINZ_USER is not set"}
    if not _backfill_lock.acquire(blocking=False):
        return {"success": True, "skipped": "running"}
    try:
        conn = _conn()
        try:
            done = conn.execute("SELECT backfill_done FROM listen_sync WHERE id = 1").fetchone()
            oldest = conn.execute("SELECT MIN(listened_at) FROM listens").fetchone()[0]
        finally:
            conn.close()
        if done and done[0]:
            return {"success": True, "skipped": "done"}
        max_ts, got, reached_start = oldest, 0, False
        idx_conn = _conn()
        try:
            index = _library_index(idx_conn)
        finally:
            idx_conn.close()
        with httpx.Client(timeout=30, headers={"User-Agent": "MediaSage"}) as client:
            for _ in range(pages):
                page = _fetch(max_ts, client, count=1000)
                if not page:
                    reached_start = True
                    break
                rows = _rows(page)
                conn = _conn()
                try:
                    conn.executemany(
                        "INSERT OR IGNORE INTO listens (listened_at, artist, title, duration_ms, rating_key, mbid) "
                        "VALUES (?, ?, ?, ?, ?, ?)", [(ts, a, t, d, match_key(index, a, t, m), m) for ts, a, t, d, m in rows])
                    conn.commit()
                finally:
                    conn.close()
                got += len(rows)
                max_ts = min(r[0] for r in rows)
        conn = _conn()
        try:
            conn.execute("INSERT OR IGNORE INTO listen_sync (id) VALUES (1)")
            if reached_start:
                conn.execute("UPDATE listen_sync SET backfill_done = ? WHERE id = 1", (int(time.time()),))
            total = conn.execute("SELECT COUNT(*) FROM listens").fetchone()[0]
            conn.execute("UPDATE listen_sync SET total = ? WHERE id = 1", (total,))
            conn.commit()
        finally:
            conn.close()
        logger.info("ListenBrainz history: %d older listens fetched (%d stored)%s", got, total,
                    ", reached the first one" if reached_start else "")
        return {"success": True, "new": got, "total": total, "done": reached_start}
    except Exception as e:
        logger.warning("ListenBrainz history fetch failed: %s", e)
        return {"success": False, "error": str(e)}
    finally:
        _backfill_lock.release()


def backfill_in_background() -> None:
    """Start backfill() in a thread unless it finished before; cheap to call at every sync."""
    if not enabled() or _backfill_lock.locked():
        return
    conn = _conn()
    try:
        done = conn.execute("SELECT backfill_done FROM listen_sync WHERE id = 1").fetchone()
    finally:
        conn.close()
    if not (done and done[0]):
        threading.Thread(target=backfill, daemon=True, name="listenbrainz-history").start()


def rematch() -> int:
    """Match stored listens again (after a library sync added tracks). Returns how many gained a track."""
    conn = _conn()
    try:
        index = _library_index(conn)
        rows = conn.execute(
            "SELECT listened_at, artist, title, mbid FROM listens WHERE rating_key IS NULL").fetchall()
        updates = [(k, ts, a, t) for ts, a, t, m in rows if (k := match_key(index, a, t, m))]
        conn.executemany("UPDATE listens SET rating_key = ? WHERE listened_at = ? AND artist = ? AND title = ?",
                         updates)
        conn.commit()
        return len(updates)
    finally:
        conn.close()


def after_library_sync() -> None:
    if enabled():
        try:
            rematch()
        except Exception:
            logger.exception("Re-matching listens failed")


# =============================================================================
# Reading
# =============================================================================


def _listens(since: int = 0, until: int | None = None) -> list[tuple[int, str | None, int | None, str, str]]:
    """(listened_at, rating_key, duration_ms, artist, title) in time order."""
    conn = _conn()
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT listened_at, rating_key, duration_ms, artist, title FROM listens "
            "WHERE listened_at > ? AND listened_at <= ? ORDER BY listened_at",
            (since, until or 2**40),
        )]
    finally:
        conn.close()


def cut_short(listens: list[tuple]) -> set[int]:
    """Indexes of listens that were followed by another track before SKIP_CUT of their duration."""
    out = set()
    for i in range(len(listens) - 1):
        ts, _, duration, _ = listens[i][:4]
        gap = listens[i + 1][0] - ts
        if duration and 0 < gap < 3600 and gap < SKIP_CUT * duration / 1000:
            out.add(i)
    return out


def playlist_report(keys: list[str], since: datetime | str | None, until: datetime | None = None) -> dict[str, Any]:
    """How a playlist (its tracks in order) was listened to since it was made."""
    if isinstance(since, str):
        since = datetime.fromisoformat(since)
    start = int(since.timestamp()) if since else int(time.time()) - 7 * 86400
    end = int(until.timestamp()) if until else None
    position = {k: i for i, k in enumerate(keys)}
    # Roon saw it (backend/roon_plays.py): exact, so it wins for every track it saw
    from backend import roon_plays

    roon_heard: dict[str, int] = {}
    roon_skipped: set[str] = set()
    titles = _titles(keys)
    for ts, rk, outcome, _, title in roon_plays.plays_with_titles(start, end):
        if rk not in position:
            # Roon's title may have matched another version of a song in this playlist
            t = audio.norm_title(title or "")
            rk = next((k for k in keys if titles.get(k) == t), None)
        if rk in position:
            if outcome in ("heard", "completed"):
                roon_heard.setdefault(rk, ts)
                roon_skipped.discard(rk)
            elif outcome == "skipped" and rk not in roon_heard:
                roon_skipped.add(rk)
    listens = _listens(start, end)
    cut = cut_short(listens)
    heard_at: dict[str, int] = dict(roon_heard)
    cut_keys: set[str] = set()
    unmatched: list[tuple[int, str]] = []
    for i, (ts, rk, _, _, title) in enumerate(listens):
        if rk is None:
            # A listen not matched to the library may still be one of these tracks (another version or spelling)
            t = audio.norm_title(title)
            rk = next((k for k in keys if titles.get(k) == t), None)
            if rk is None:
                unmatched.append((ts, t))
                continue
        if rk in position and rk not in roon_skipped:
            heard_at.setdefault(rk, ts)
            if i in cut and rk not in roon_heard:
                cut_keys.add(rk)
    heard = [k for k in keys if k in heard_at]
    # Played in order? Then tracks between the first and the last heard one that were not heard were skipped,
    # unless a listen that could not be matched falls in that gap: then we do not know, and it is not counted.
    in_order = False
    passed_over: list[str] = []
    uncertain = 0
    if len(heard) >= 3:
        by_time = sorted(heard, key=lambda k: heard_at[k])
        rising = sum(1 for a, b in zip(by_time, by_time[1:]) if position[b] > position[a])
        in_order = rising >= 0.7 * (len(by_time) - 1)
        if in_order:
            # When Roon watched, only its plays bound the stretch that was listened to: a scrobble of the same
            # song from another playlist must not turn everything before it into skips
            bound = [k for k in heard if k in roon_heard] if len(roon_heard) >= 3 else heard
            lo, hi = min(position[k] for k in bound), max(position[k] for k in bound)
            for k in keys[lo:hi + 1]:
                if k in heard_at or k in roon_skipped:
                    continue
                before = max((heard_at[h] for h in heard if position[h] < position[k]), default=None)
                after = min((heard_at[h] for h in heard if position[h] > position[k]), default=None)
                if before and after and any(before < ts < after for ts, _ in unmatched):
                    uncertain += 1
                else:
                    passed_over.append(k)
    skipped = list(dict.fromkeys(sorted(roon_skipped, key=position.get) + passed_over
                                 + [k for k in heard if k in cut_keys]))
    return {
        "total": len(keys),
        "heard": len(heard),
        "skipped": len(skipped),
        "uncertain": uncertain,
        "in_order": in_order,
        "source": "roon" if roon_heard or roon_skipped else "listenbrainz",
        "heard_keys": heard,
        "skipped_keys": skipped,
        "last_heard": datetime.fromtimestamp(max(heard_at.values()), timezone.utc).isoformat() if heard_at else None,
    }


def _titles(keys: list[str]) -> dict[str, str]:
    conn = _conn()
    try:
        out = {}
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            for rk, title in conn.execute(
                    f"SELECT rating_key, title FROM tracks WHERE rating_key IN ({','.join('?' * len(chunk))})", chunk):
                out[rk] = audio.norm_title(title)
        return out
    finally:
        conn.close()


def record_report(schedule_id: str, since: str | None, report: dict[str, Any]) -> None:
    """Store a finished playlist's report (before a refresh replaces it) and its skips."""
    conn = _conn()
    try:
        conn.executemany("INSERT OR IGNORE INTO track_skips VALUES (?, ?, ?)",
                         [(k, schedule_id, since or "") for k in report.get("skipped_keys", [])])
        slim = {k: v for k, v in report.items() if not k.endswith("_keys")}
        conn.execute("INSERT OR REPLACE INTO schedule_listening VALUES (?, ?, ?)",
                     (schedule_id, json.dumps(slim), datetime.now(timezone.utc).isoformat()))
        conn.commit()
    finally:
        conn.close()


def previous_reports() -> dict[str, dict[str, Any]]:
    conn = _conn()
    try:
        return {r[0]: json.loads(r[1]) for r in conn.execute("SELECT schedule_id, report FROM schedule_listening")}
    finally:
        conn.close()


def ban(rating_key: str, schedule_id: str = "*") -> None:
    """Thumbs down: never again in this schedule's playlist ("*": in no playlist)."""
    conn = _conn()
    try:
        conn.execute("INSERT OR REPLACE INTO track_bans VALUES (?, ?, ?)",
                     (rating_key, schedule_id or "*", datetime.now(timezone.utc).isoformat()))
        conn.commit()
    finally:
        conn.close()


def unban(rating_key: str, schedule_id: str = "*") -> None:
    conn = _conn()
    try:
        conn.execute("DELETE FROM track_bans WHERE rating_key = ? AND schedule_id = ?", (rating_key, schedule_id or "*"))
        conn.commit()
    finally:
        conn.close()


def banned(schedule_id: str | None = None) -> list[str]:
    """Tracks with a thumbs down for this schedule, plus those banned everywhere."""
    conn = _conn()
    try:
        return [r[0] for r in conn.execute(
            "SELECT rating_key FROM track_bans WHERE schedule_id = '*' OR schedule_id = ?", (schedule_id or "*",))]
    finally:
        conn.close()


def feedback(schedule_id: str | None = None) -> tuple[dict[str, float], set[str]]:
    """(score adjustment per track, tracks to leave out). Plays add a little, skips subtract more."""
    bans = set(banned(schedule_id))
    if not enabled():
        return {}, bans
    conn = _conn()
    try:
        plays = Counter(dict(conn.execute(
            "SELECT rating_key, COUNT(*) FROM listens WHERE rating_key IS NOT NULL AND listened_at > ? "
            "GROUP BY rating_key", (int(time.time()) - PLAYS_DAYS * 86400,))))
        skips = Counter(dict(conn.execute("SELECT rating_key, COUNT(*) FROM track_skips GROUP BY rating_key")))
        recent = {r[0] for r in conn.execute(
            "SELECT DISTINCT rating_key FROM listens WHERE rating_key IS NOT NULL AND listened_at > ?",
            (int(time.time()) - RECENT_DAYS * 86400,))}
    finally:
        conn.close()
    # Include direct Roon skips alongside scheduled playlist skips
    roon_skips: Counter = Counter()
    try:
        from backend import roon_plays

        for _, rk, outcome, _, _ in roon_plays.plays(int(time.time()) - PLAYS_DAYS * 86400):
            if rk and outcome == "skipped":
                roon_skips[rk] += 1
    except Exception as e:
        logger.debug("Direct Roon skips unavailable for feedback: %s", e)
    all_skips = skips + roon_skips
    scores: dict[str, float] = {}
    leave_out = set(recent) | bans
    completed = roon_completed()
    for key in set(plays) | set(all_skips):
        p, s = plays.get(key, 0) + completed.get(key, 0), all_skips.get(key, 0)
        if s >= 2 and s > p:
            leave_out.add(key)
        scores[key] = PLAYED_BONUS * min(plays.get(key, 0), 4) - 1.0 * s
    # Played to the end in Roon: a stronger yes than a scrobble (which only needs half the track)
    for key, n in completed.items():
        scores[key] = scores.get(key, 0) + COMPLETED_BONUS * min(n, 3)
    return scores, leave_out


# Small on purpose: at 0.3 almost half of every mix was a song heard before (17% of the library is). What you like is
# in the taste model, by sound; these only tip the balance between equals.
PLAYED_BONUS = 0.1
COMPLETED_BONUS = 0.1
PLAYS_DAYS = 365         # plays older than this say little about now (the history goes back to 2013)
TASTE_DAYS = 60


def roon_completed(days: int = TASTE_DAYS) -> Counter:
    """How often Roon saw each track played to the end in the last `days`."""
    try:
        from backend import roon_plays

        return Counter(rk for _, rk, outcome, _, _ in roon_plays.plays(int(time.time()) - days * 86400)
                       if rk and outcome == "completed")
    except Exception as e:
        logger.warning("Roon plays not read: %s", e)
        return Counter()


def moment_artists(weekday: int | None, daypart: str | None, days: int = 120, limit: int = 8) -> list[str]:
    """Artists played most at this weekday + daypart (at least 3 listens)."""
    if not enabled() or weekday is None or not daypart:
        return []
    from backend import dayparts

    tz = _tz()
    counts: Counter = Counter()
    for ts, _, _, artist, _ in _listens(int(time.time()) - days * 86400):
        if dayparts.at(datetime.fromtimestamp(ts, tz)) == (weekday, daypart):
            counts[artist] += 1
    return [a for a, n in counts.most_common(limit) if n >= 3]


def library_track(artist: str, title: str) -> dict[str, str] | None:
    """The library track a Roon title is, with its album (for the artwork). Uses indexed SQL lookup."""
    hit = library_cache.match_track_key(artist, title)
    if not hit and " / " in artist:
        hit = library_cache.match_track_key(artist.split(" / ")[0], title)
    return hit


SAME_LISTEN = 20 * 60  # a Roon play and a scrobble of the same track this close together are one listen


def history(since: int = 0, until: int | None = None) -> list[tuple[int, str | None, str, str]]:
    """(time, rating_key, artist, title) from ListenBrainz plus what Roon played that never got scrobbled."""
    until = until or 2**40
    out = [(ts, rk, artist, title) for ts, rk, _, artist, title in _listens(since, until)]
    times: dict[str, list[int]] = {}
    for ts, _, _, title in out:
        times.setdefault(audio.norm_title(title), []).append(ts)
    conn = _conn()
    try:
        rows = conn.execute("SELECT started_at, rating_key, artist, title FROM roon_plays WHERE started_at > ? AND "
                            "started_at <= ? AND outcome IN ('completed', 'heard')", (since, until)).fetchall()
    except sqlite3.Error:  # Roon control is off: no such table
        rows = []
    finally:
        conn.close()
    for ts, rk, artist, title in rows:
        if not any(abs(ts - t) < SAME_LISTEN for t in times.get(audio.norm_title(title), [])):
            out.append((int(ts), rk, artist, title))
    return sorted(out, key=lambda r: r[0])


def recent(count: int = 24, days: int = 30, now: int | None = None) -> dict[str, Any]:
    """The last tracks you heard and your artists of the last `days`, with the album of each for the artwork."""
    now = now or int(time.time())
    heard = history(now - days * 86400, now)
    conn = _conn()
    try:
        keys = list({rk for _, rk, _, _ in heard if rk})
        albums: dict[str, str] = {}
        for i in range(0, len(keys), 900):
            part = keys[i:i + 900]
            albums.update(conn.execute(
                f"SELECT rating_key, parent_rating_key FROM tracks WHERE rating_key IN ({','.join('?' * len(part))})", part))
    finally:
        conn.close()
    artists: dict[str, dict[str, Any]] = {}
    for _, rk, artist, _ in heard:
        a = artists.setdefault(audio.primary_artist(artist), {"artist": artist, "plays": 0, "album_key": None})
        a["plays"] += 1
        a["album_key"] = albums.get(rk) or a["album_key"]
    last, seen = [], set()
    for ts, rk, artist, title in reversed(heard):
        same = (audio.primary_artist(artist), audio.norm_title(title))
        if same not in seen:
            seen.add(same)
            last.append({"at": ts, "artist": artist, "title": title, "rating_key": rk, "album_key": albums.get(rk)})
        if len(last) >= count:
            break
    return {"days": days, "listens": len(heard), "recent": last,
            "artists": sorted(artists.values(), key=lambda a: -a["plays"])[:12]}


IDEA_DAYS = 14        # "lately"
MISSED_DAYS = 120     # not heard for this long...
MISSED_LISTENS = 8    # ...while played at least this often before


_JOINED = re.compile(r"\s*(?:&|;|,|/|\bfeat\.?|\bwith\b|\ben\b)\s*", re.I)


def _lead_artist(name: str, known: set[str]) -> str:
    """"Ben Folds & Rupert Gregson-Williams" -> "Ben Folds": a credit of artists who each are in the library on their
    own. A group stays whole: nobody in the library is called just "Wind" or "Garfunkel"."""
    parts = [p for p in _JOINED.split(name) if p]
    return parts[0] if len(parts) > 1 and all(audio.norm_artist(p) in known for p in parts) else name


def ideas(now: datetime | None = None) -> dict[str, list[str]]:
    """Artists to suggest a playlist from. Each artist appears once, in the first list that has it."""
    if not enabled():
        return {"moment": [], "lately": [], "missed": []}
    from backend import dayparts

    tz = _tz()
    now = now or datetime.now(tz)
    moment = dayparts.at(now)
    end = int(now.timestamp())
    known = {audio.norm_artist(a) for a in library_cache.get_artist_names()}
    at_moment, lately, before, last = Counter(), Counter(), Counter(), {}
    for ts, _, artist, _ in history(0, end):
        if not artist or audio.norm_artist(artist) == audio.norm_artist("Various Artists"):
            continue
        artist = _lead_artist(artist, known)
        last[artist] = ts
        if ts > end - IDEA_DAYS * 86400:
            lately[artist] += 1
        elif ts <= end - MISSED_DAYS * 86400:
            before[artist] += 1
        if ts > end - MISSED_DAYS * 86400 and dayparts.at(datetime.fromtimestamp(ts, tz)) == moment:
            at_moment[artist] += 1
    lists = {
        "moment": [a for a, n in at_moment.most_common(20) if n >= 3],
        "lately": [a for a, n in lately.most_common(20) if n >= 3],
        "missed": [a for a, n in before.most_common(200) if n >= MISSED_LISTENS and last[a] <= end - MISSED_DAYS * 86400],
    }
    seen: set[str] = set()
    out = {}
    for name, artists in lists.items():
        out[name] = [a for a in artists if a not in seen][:8]
        seen.update(out[name])
    return out


def status() -> dict[str, Any]:
    if not enabled():
        return {"enabled": False}
    conn = _conn()
    try:
        row = conn.execute("SELECT * FROM listen_sync WHERE id = 1").fetchone()
        matched = conn.execute("SELECT COUNT(*) FROM listens WHERE rating_key IS NOT NULL").fetchone()[0]
        week = conn.execute("SELECT COUNT(*) FROM listens WHERE listened_at > ?",
                            (int(time.time()) - 7 * 86400,)).fetchone()[0]
        skips = conn.execute("SELECT COUNT(*) FROM track_skips").fetchone()[0]
    finally:
        conn.close()
    return {
        "enabled": True,
        "user": user(),
        "listens": row["total"] if row else 0,
        "matched": matched,
        "last_7_days": week,
        "skips_recorded": skips,
        "synced_at": row["synced_at"] if row else None,
        "newest": datetime.fromtimestamp(row["newest"], timezone.utc).isoformat() if row and row["newest"] else None,
        "error": row["error"] if row else None,
        "history_complete": bool(row and row["backfill_done"]),
        "roon_plays": _roon_status(),
    }


def _roon_status() -> dict[str, Any] | None:
    try:
        from backend import roon_plays

        return roon_plays.status()
    except Exception:
        return None



def week_summary(schedules: list[dict[str, Any]], runs_by_schedule: dict[str, list[dict[str, Any]]],
                 keys_by_schedule: dict[str, list[str]], days: int = 7) -> dict[str, Any]:
    """What happened with the generated playlists in the last `days`: per playlist heard / skipped, and the
    weekday + daypart at which mix tracks were played most."""
    from backend import dayparts

    since = int(time.time()) - days * 86400
    listens = _listens(since)
    tz = _tz()
    per = []
    moments: Counter = Counter()
    all_keys: set[str] = set()
    for s in schedules:
        keys = set(keys_by_schedule.get(s["id"], []))
        all_keys |= keys
        heard = {rk for _, rk, *_ in listens if rk in keys}
        skipped = 0
        for run in runs_by_schedule.get(s["id"], []):
            if run.get("report") and run["run_at"] >= datetime.fromtimestamp(since, timezone.utc).isoformat():
                skipped += run["report"].get("skipped") or 0
        per.append({"id": s["id"], "name": s["playlist_title"], "heard": len(heard), "skipped": skipped})
    for ts, rk, *_ in listens:
        if rk in all_keys:
            weekday, part = dayparts.at(datetime.fromtimestamp(ts, tz))
            moments[dayparts.label_nl(weekday, part)] += 1
    best = moments.most_common(1)[0][0] if moments else None
    return {
        "days": days,
        "listens": len(listens),
        "from_mixes": sum(1 for _, rk, *_ in listens if rk in all_keys),
        "playlists": sorted(per, key=lambda p: -p["heard"]),
        "best_moment": best,
    }
