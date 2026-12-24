"""Fork addition: what was really played in Roon, and for how long (exact skips).

ListenBrainz only hears tracks that were scrobbled (played long enough) and can only infer skips from gaps.
The Roon extension (backend/roon_control.py) sees every zone live: when the track in a zone changes, this
records how far the previous one got. A track that changed while playing before half its length (or four
minutes) is a skip; stopping or pausing is not. The plays feed the playlist reports (listening.py).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from backend import library_cache

logger = logging.getLogger(__name__)

HEARD_SHARE = 0.5       # like scrobbling: half the track, or HEARD_MAX_S
HEARD_MAX_S = 240
COMPLETED_SHARE = 0.9
IDLE_FLUSH_S = 600      # flush paused/stopped heard tracks after 10 minutes
_QUEUE_MAX = 256

_lock = threading.Lock()
_zones: dict[str, dict[str, Any]] = {}
_index: dict[str, Any] = {"at": 0.0, "map": {}}
_ensured_dbs: set[str] = set()

_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=_QUEUE_MAX)
_worker_started = False
_worker_thread: threading.Thread | None = None
_worker_lock = threading.Lock()


def _ensure(conn) -> None:
    db_key = str(library_cache.DB_PATH)
    if db_key in _ensured_dbs:
        return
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
    _ensured_dbs.add(db_key)


def _worker_loop() -> None:
    while True:
        item = _queue.get()
        if item is None:
            _queue.task_done()
            break
        zone_name, cur = item
        try:
            _finish(zone_name, cur)
        except Exception as e:
            logger.warning("Roon play background write failed: %s", e)
        finally:
            _queue.task_done()


def start_worker() -> None:
    """Start the background writer thread so roonapi's WebSocket callback never blocks on disk/DB I/O."""
    global _worker_started, _worker_thread
    with _worker_lock:
        if _worker_started and _worker_thread and _worker_thread.is_alive():
            return
        _worker_started = True
        _worker_thread = threading.Thread(target=_worker_loop, name="roon-plays-writer", daemon=True)
        _worker_thread.start()


def stop_worker(timeout: float = 5.0) -> None:
    """Flush active zones and stop the background writer thread cleanly."""
    global _worker_started, _worker_thread
    flush()
    with _worker_lock:
        if not _worker_started:
            return
        _worker_started = False
        thread = _worker_thread
        _worker_thread = None
    try:
        _queue.put_nowait(None)
    except queue.Full:
        pass
    if thread and thread.is_alive():
        thread.join(timeout=timeout)


def _dispatch_finish(zone_name: str, cur: dict[str, Any]) -> None:
    """Enqueue for background write when worker runs; run synchronously otherwise (keeps unit tests simple)."""
    if not _worker_started:
        _finish(zone_name, cur)
        return
    try:
        _queue.put_nowait((zone_name, dict(cur)))
    except queue.Full:
        try:
            _queue.get_nowait()
            _queue.task_done()
        except queue.Empty:
            pass
        try:
            _queue.put_nowait((zone_name, dict(cur)))
        except queue.Full:
            logger.warning("Roon plays queue full; dropping play for %s", cur.get("title"))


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

    # Prefer indexed SQL lookup (0 MB RAM) when available
    if hasattr(library_cache, "match_track_key"):
        found = library_cache.match_track_key(artist, title)
        if found:
            return found["rating_key"]

    if time.time() - _index["at"] > 3600:
        conn = library_cache.ensure_db_initialized()
        try:
            _index.update(map=listening._library_index(conn), at=time.time())
        finally:
            conn.close()
    return listening.match_key(_index["map"], artist, title)


def _effective_played_s(cur: dict[str, Any]) -> float:
    """Avoid counting a 1-second scrub to 95% as completed: cap seek progress by accumulated play time
    (allowing a small grace margin for initial mid-track join or sparse seek updates)."""
    max_seek = float(cur.get("max_seek") or 0.0)
    accum = float(cur.get("accum_played") or 0.0)
    joined_seek = float(cur.get("joined_seek") or 0.0)
    if accum <= 0.0 and joined_seek <= 0.0:
        return max_seek
    # If the user jumped forward far ahead of real time spent playing, cap at real time + joined position + 15s
    if max_seek > accum + joined_seek + 15.0 and accum > 0.0:
        return max(0.0, accum + joined_seek)
    return max_seek


def _finish(zone_name: str, cur: dict[str, Any]) -> None:
    played = _effective_played_s(cur)
    was_playing = bool(cur.get("playing") or cur.get("was_playing_before_change"))
    outcome = classify(played, cur["length"], was_playing)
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


def flush(now: float | None = None, idle_only: bool = False) -> int:
    """Record active heard zones (all on shutdown, or only long-paused/stopped when idle_only=True)."""
    now = now or time.time()
    flushed: list[tuple[str, dict[str, Any]]] = []
    with _lock:
        for zone_id in list(_zones):
            cur = _zones[zone_id]
            if idle_only:
                if cur.get("playing") or (now - float(cur.get("last_seen") or now)) < IDLE_FLUSH_S:
                    continue
            zone_name = cur.get("zone_name") or zone_id
            _zones.pop(zone_id, None)
            if cur.get("heard"):
                flushed.append((zone_name, cur))
    for zone_name, cur in flushed:
        try:
            _dispatch_finish(zone_name, cur)
        except Exception as e:
            logger.warning("Roon flush failed for %s: %s", zone_name, e)
    return len(flushed)


def observe(zone_id: str, zone: dict[str, Any], now: float | None = None) -> None:
    """Feed one zone's state (as roonapi keeps it). Records the previous track when the track changes."""
    now = now or time.time()
    np_ = zone.get("now_playing") or {}
    lines = np_.get("three_line") or {}
    ident = (lines.get("line1") or "", lines.get("line2") or "", lines.get("line3") or "", np_.get("length"))
    state = zone.get("state") or ""
    playing = state == "playing"
    loading = state == "loading"
    name = zone.get("display_name") or zone_id
    to_finish: tuple[str, dict[str, Any]] | None = None
    with _lock:
        cur = _zones.get(zone_id)
        if cur and cur["ident"] != ident:
            if cur["heard"]:
                to_finish = (name, dict(cur))
            cur = None
        if not ident[0]:
            if cur and cur["heard"] and to_finish is None:
                to_finish = (cur.get("zone_name") or name, dict(cur))
            _zones.pop(zone_id, None)
        else:
            seek = np_.get("seek_position")
            if cur is None:
                joined = float(seek or 0)
                # Joined mid-track (a restart): the track started `seek` seconds ago
                cur = _zones[zone_id] = {
                    "ident": ident, "title": ident[0], "artist": ident[1], "album": ident[2],
                    "length": ident[3], "started": now - joined, "max_seek": 0.0,
                    "joined_seek": joined, "accum_played": 0.0, "last_seen": now,
                    "playing": playing, "was_playing_before_change": playing,
                    "heard": playing, "zone_name": name,
                }
            else:
                dt = max(0.0, now - float(cur.get("last_seen") or now))
                if cur.get("playing") and dt <= 600:
                    cur["accum_played"] = float(cur.get("accum_played") or 0.0) + dt
                cur["last_seen"] = now
                cur["zone_name"] = name
                if playing:
                    cur["was_playing_before_change"] = True
                elif not loading:
                    # Only clear playing-before-change on explicit paused/stopped, not transient loading before track skip
                    cur["was_playing_before_change"] = False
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
    if to_finish is not None:
        try:
            _dispatch_finish(to_finish[0], to_finish[1])
        except Exception as e:
            logger.warning("Roon play not recorded: %s", e)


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


def rematch() -> int:
    """Backfill rating_key on unmatched roon_plays rows after a library sync."""
    from backend import listening

    conn = library_cache.ensure_db_initialized()
    try:
        _ensure(conn)
        rows = conn.execute(
            "SELECT started_at, zone, artist, title FROM roon_plays WHERE rating_key IS NULL"
        ).fetchall()
        if not rows:
            return 0
        index = None
        updates: list[tuple[str, int, str]] = []
        for started_at, zone, artist, title in rows:
            rk = None
            if hasattr(library_cache, "match_track_key"):
                hit = library_cache.match_track_key(artist or "", title or "")
                rk = hit["rating_key"] if hit else None
            if not rk:
                if index is None:
                    index = listening._library_index(conn)
                rk = listening.match_key(index, artist or "", title or "")
            if rk:
                updates.append((rk, started_at, zone))
        if updates:
            conn.executemany(
                "UPDATE roon_plays SET rating_key = ? WHERE started_at = ? AND zone = ?",
                updates,
            )
            conn.commit()
        return len(updates)
    finally:
        conn.close()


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
