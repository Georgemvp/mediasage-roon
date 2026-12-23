"""Fork addition: what was really played in Roon, and for how long (exact skips).

ListenBrainz only hears tracks that were scrobbled (played long enough) and can only infer skips from gaps.
The Roon extension (backend/roon_control.py) sees every zone live: when the track in a zone changes, this
records how far the previous one got. A track that changed while playing before half its length (or four
minutes) is a skip; stopping or pausing is not. The plays feed the playlist reports (listening.py).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from backend import library_cache

logger = logging.getLogger(__name__)

HEARD_SHARE = 0.5       # like scrobbling: half the track, or HEARD_MAX_S
HEARD_MAX_S = 240
COMPLETED_SHARE = 0.9

_lock = threading.Lock()
_zones: dict[str, dict[str, Any]] = {}
_index: dict[str, Any] = {"at": 0.0, "map": {}}


def _ensure(conn) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS roon_plays (
            started_at INTEGER NOT NULL,
            zone TEXT NOT NULL,
            artist TEXT, title TEXT, album TEXT,
            length_s REAL, played_s REAL,
            outcome TEXT NOT NULL,
            rating_key TEXT,
            PRIMARY KEY (started_at, zone)
        );
        CREATE INDEX IF NOT EXISTS idx_roon_plays_key ON roon_plays(rating_key);
    """)


def classify(played_s: float, length_s: float | None, was_playing: bool) -> str:
    """completed, heard, skipped (moved on while playing) or stopped (paused/stopped before it was heard)."""
    if length_s and played_s >= COMPLETED_SHARE * length_s:
        return "completed"
    if played_s >= min(HEARD_MAX_S, HEARD_SHARE * length_s if length_s else HEARD_MAX_S):
        return "heard"
    return "skipped" if was_playing else "stopped"


def _rating_key(artist: str, title: str) -> str | None:
    """The library track Roon is playing. Roon shows its own title ("Brothers in Arms [Edited Version]"), which can
    match another version of the song than the one in the playlist: a version a recent playlist had wins."""
    from backend import listening, runlog, variety

    song = variety.song_key(artist, title)
    for t in runlog.recent_tracks(72):
        if t["rating_key"] and variety.song_key(t.get("artist") or "", t.get("title") or "") == song:
            return t["rating_key"]

    if time.time() - _index["at"] > 3600:
        conn = library_cache.ensure_db_initialized()
        try:
            _index.update(map=listening._library_index(conn), at=time.time())
        finally:
            conn.close()
    return listening.match_key(_index["map"], artist, title)


def _finish(zone_name: str, cur: dict[str, Any]) -> None:
    played = cur["max_seek"]
    outcome = classify(played, cur["length"], cur["playing"])
    rk = _rating_key(cur["artist"], cur["title"])
    conn = library_cache.ensure_db_initialized()
    try:
        _ensure(conn)
        conn.execute("INSERT OR REPLACE INTO roon_plays VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (int(cur["started"]), zone_name, cur["artist"], cur["title"], cur["album"], cur["length"],
                      round(played, 1), outcome, rk))
        conn.commit()
    finally:
        conn.close()
    from backend import runlog

    runlog.write("plays", {"zone": zone_name, "artist": cur["artist"], "title": cur["title"], "rating_key": rk,
                           "length_s": cur["length"], "played_s": round(played, 1), "outcome": outcome,
                           "playlist": _playlist_of(rk), "shuffle": cur.get("shuffle"),
                           "auto_radio": cur.get("auto_radio")})


def _playlist_of(rk: str | None) -> str | None:
    """Which recent MediaSage playlist had this track (None: something else, e.g. Roon Radio after the end)."""
    if not rk:
        return None
    from backend import runlog

    for t in runlog.recent_tracks(72):     # newest run first
        if t["rating_key"] == rk:
            return t.get("schedule") or t.get("title_run")
    return None


def observe(zone_id: str, zone: dict[str, Any], now: float | None = None) -> None:
    """Feed one zone's state (as roonapi keeps it). Records the previous track when the track changes."""
    now = now or time.time()
    np_ = zone.get("now_playing") or {}
    lines = np_.get("three_line") or {}
    ident = (lines.get("line1") or "", lines.get("line2") or "", lines.get("line3") or "", np_.get("length"))
    playing = zone.get("state") == "playing"
    name = zone.get("display_name") or zone_id
    with _lock:
        cur = _zones.get(zone_id)
        if cur and cur["ident"] != ident:
            try:
                # Never seen playing: a track left paused since before a restart. It was logged again after every one.
                if cur["heard"]:
                    _finish(name, cur)
            except Exception as e:
                logger.warning("Roon play not recorded: %s", e)
            cur = None
        if not ident[0]:
            _zones.pop(zone_id, None)
            return
        seek = np_.get("seek_position")
        if cur is None:
            # Joined mid-track (a restart): the track started `seek` seconds ago
            cur = _zones[zone_id] = {"ident": ident, "title": ident[0], "artist": ident[1], "album": ident[2],
                                     "length": ident[3], "started": now - float(seek or 0), "max_seek": 0.0,
                                     "playing": playing, "heard": playing}
        if seek is not None:
            cur["max_seek"] = max(cur["max_seek"], float(seek))
        # While playing, Roon reports the position in zones_seek_changed, which roonapi stores on the ZONE
        # (zone["seek_position"]); now_playing's copy only moves on the next zones_changed. Reading only that
        # one recorded fully played tracks as skipped at 0 s (TV Speakers, 2026-12-20). The zone value can
        # still be the previous track's right after a change, so it only counts up to the time elapsed.
        zseek = zone.get("seek_position")
        if zseek is not None and float(zseek) <= now - cur["started"] + 5:
            cur["max_seek"] = max(cur["max_seek"], float(zseek))
        cur["playing"] = playing
        cur["heard"] = cur["heard"] or playing
        settings = zone.get("settings") or {}
        cur["shuffle"], cur["auto_radio"] = settings.get("shuffle"), settings.get("auto_radio")


def on_state(api) -> Any:
    """roonapi state callback for this api."""
    def callback(event: str, changed: list[str]) -> None:
        try:
            for zone_id in changed:
                zone = (api.zones or {}).get(zone_id)
                if zone:
                    observe(zone_id, zone)
        except Exception as e:  # a callback must never break roonapi's thread
            logger.warning("Roon state callback failed: %s", e)
    return callback


def plays_with_titles(since: int, until: int | None = None) -> list[tuple[int, str | None, str, str, str]]:
    """(started_at, rating_key, outcome, artist, title) in time order."""
    conn = library_cache.ensure_db_initialized()
    try:
        _ensure(conn)
        return [tuple(r) for r in conn.execute(
            "SELECT started_at, rating_key, outcome, artist, title FROM roon_plays "
            "WHERE started_at > ? AND started_at <= ? ORDER BY started_at", (since, until or 2**40))]
    finally:
        conn.close()


def plays(since: int, until: int | None = None) -> list[tuple[int, str | None, str, float | None, float]]:
    """(started_at, rating_key, outcome, length_s, played_s) in time order."""
    conn = library_cache.ensure_db_initialized()
    try:
        _ensure(conn)
        return [tuple(r) for r in conn.execute(
            "SELECT started_at, rating_key, outcome, length_s, played_s FROM roon_plays "
            "WHERE started_at > ? AND started_at <= ? ORDER BY started_at", (since, until or 2**40))]
    finally:
        conn.close()


def status() -> dict[str, Any]:
    conn = library_cache.ensure_db_initialized()
    try:
        _ensure(conn)
        rows = conn.execute("SELECT outcome, COUNT(*) FROM roon_plays WHERE started_at > ? GROUP BY outcome",
                            (int(time.time()) - 7 * 86400,)).fetchall()
        total = conn.execute("SELECT COUNT(*), MAX(started_at) FROM roon_plays").fetchone()
    finally:
        conn.close()
    return {"last_7_days": {r[0]: r[1] for r in rows}, "total": total[0], "newest": total[1],
            "zones_watched": len(_zones)}
