"""Fork addition: use what Plex knows about how a track *sounds* (ideas from MusicSeed).

Upstream MediaSage hands the AI a random sample of up to 500 "artist - title (album, year)" lines, so
the AI knows nothing about the sound of a track it has not heard of. Plex Pass' sonic analysis
already knows: every analysed track has mood tags (Warm, Melancholy, Rousing, ...) and a sonic
vector that /library/metadata/<id>/nearest searches. This module:

- caches the per-track moods (one Plex request per mood, ~280 for a full library, about once a day);
- lets the AI pick moods from the library's own mood vocabulary for a request, and ranks the
  candidate pool by them instead of sampling it blindly (with a share of random picks for discovery);
- adds a seed track's sonic neighbours to the pool;
- skips the tracks a scheduled playlist played last time (novelty), and
- orders the final playlist so neighbouring tracks sound alike (sonic distance where Plex knows it,
  mood overlap where it does not).

Everything here is optional: without Plex, sonic analysis or a mood cache the generator falls back to
upstream behaviour.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Iterable

from backend import library_cache

logger = logging.getLogger(__name__)

MOOD_SYNC_EVERY_S = 20 * 3600     # re-read moods at most this often (after syncs / at start)
SQL_CHUNK = 900                   # SQLite parameter limit is 999
EXPLORE_SHARE = 0.25              # part of the pool that is random, so playlists don't calcify
SEED_NEIGHBOURS = 600
FLOW_NEIGHBOURS = 1000
FLOW_WORKERS = 4

_sync_lock = threading.Lock()


# =============================================================================
# Mood cache
# =============================================================================


def _ensure(conn) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS track_moods (
            rating_key TEXT NOT NULL,
            mood TEXT NOT NULL,
            PRIMARY KEY (rating_key, mood)
        );
        CREATE INDEX IF NOT EXISTS idx_track_moods_mood ON track_moods(mood);
        CREATE TABLE IF NOT EXISTS mood_sync (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            synced_at TEXT,
            mood_count INTEGER,
            tagged_tracks INTEGER,
            duration_ms INTEGER
        );
    """)


def _conn():
    conn = library_cache.ensure_db_initialized()
    _ensure(conn)
    return conn


def mood_sync_state() -> dict[str, Any]:
    conn = _conn()
    try:
        row = conn.execute("SELECT * FROM mood_sync WHERE id = 1").fetchone()
        return dict(row) if row else {"synced_at": None, "mood_count": 0, "tagged_tracks": 0, "duration_ms": None}
    finally:
        conn.close()


def has_moods() -> bool:
    conn = _conn()
    try:
        return conn.execute("SELECT 1 FROM track_moods LIMIT 1").fetchone() is not None
    finally:
        conn.close()


def mood_sync_due() -> bool:
    synced = mood_sync_state().get("synced_at")
    if not synced:
        return True
    try:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(synced)
    except ValueError:
        return True
    return age.total_seconds() >= MOOD_SYNC_EVERY_S


def sync_moods(media_client: Any) -> dict[str, Any]:
    """Read every mood's tracks from Plex and replace the mood cache in one transaction."""
    if not hasattr(media_client, "get_mood_tags"):
        return {"success": False, "error": "Moods need Plex"}
    if not _sync_lock.acquire(blocking=False):
        return {"success": False, "error": "Mood sync already running"}
    start = time.time()
    try:
        tags = media_client.get_mood_tags()
        rows: list[tuple[str, str]] = []
        for mood_id, name in tags:
            rows.extend((key, name) for key in media_client.get_mood_track_keys(mood_id))
        conn = _conn()
        try:
            conn.execute("DELETE FROM track_moods")
            conn.executemany("INSERT OR IGNORE INTO track_moods (rating_key, mood) VALUES (?, ?)", rows)
            tagged = conn.execute("SELECT COUNT(DISTINCT rating_key) FROM track_moods").fetchone()[0]
            duration_ms = int((time.time() - start) * 1000)
            conn.execute(
                "INSERT OR REPLACE INTO mood_sync (id, synced_at, mood_count, tagged_tracks, duration_ms) "
                "VALUES (1, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), len(tags), tagged, duration_ms),
            )
            conn.commit()
        finally:
            conn.close()
        logger.info("Mood sync: %d moods, %d tagged tracks in %d ms", len(tags), tagged, duration_ms)
        return {"success": True, "moods": len(tags), "tagged_tracks": tagged, "duration_ms": duration_ms}
    except Exception as e:
        logger.exception("Mood sync failed")
        return {"success": False, "error": str(e)}
    finally:
        _sync_lock.release()


def sync_moods_if_due() -> None:
    """after_sync hook / startup: refresh the mood cache when it is old. Never raises."""
    try:
        from backend.config import get_current_media_client

        if not mood_sync_due():
            return
        client = get_current_media_client()
        if client and hasattr(client, "get_mood_tags") and client.is_connected():
            sync_moods(client)
    except Exception:
        logger.exception("Mood sync step failed")


def moods_for(rating_keys: Iterable[str]) -> dict[str, list[str]]:
    keys = list(dict.fromkeys(rating_keys))
    out: dict[str, list[str]] = {}
    if not keys:
        return out
    conn = _conn()
    try:
        for i in range(0, len(keys), SQL_CHUNK):
            chunk = keys[i : i + SQL_CHUNK]
            marks = ",".join("?" * len(chunk))
            for row in conn.execute(
                f"SELECT rating_key, mood FROM track_moods WHERE rating_key IN ({marks}) ORDER BY mood", chunk
            ):
                out.setdefault(row[0], []).append(row[1])
        return out
    finally:
        conn.close()


def mood_vocabulary() -> list[tuple[str, int]]:
    """(mood, track count), most common first."""
    conn = _conn()
    try:
        return [
            (row[0], row[1])
            for row in conn.execute("SELECT mood, COUNT(*) AS n FROM track_moods GROUP BY mood ORDER BY n DESC, mood")
        ]
    finally:
        conn.close()


def mood_scores(moods: list[str]) -> dict[str, int]:
    """How many of the wanted moods each tagged track has."""
    if not moods:
        return {}
    conn = _conn()
    try:
        marks = ",".join("?" * len(moods))
        return {
            row[0]: row[1]
            for row in conn.execute(
                f"SELECT rating_key, COUNT(*) FROM track_moods WHERE mood IN ({marks}) GROUP BY rating_key", moods
            )
        }
    finally:
        conn.close()


# =============================================================================
# Choosing moods for a request
# =============================================================================

MOOD_SYSTEM = """You map a playlist request to mood tags from a music library.

You get the request and the library's mood vocabulary (the only tags that exist). Pick the 5 to 8
tags that best describe how the tracks in this playlist should sound and feel. Prefer specific
tags over generic ones, and never pick tags that contradict the request.

Return ONLY a JSON array of tag names exactly as written in the vocabulary, e.g. ["Warm", "Mellow"]."""


def choose_moods(llm_client: Any, request_text: str, vocabulary: list[tuple[str, int]]) -> tuple[list[str], Any]:
    """Ask the AI for moods from the vocabulary. Returns (moods, LLM response or None). Never raises."""
    if not request_text or not vocabulary:
        return [], None
    names = {name.lower(): name for name, _ in vocabulary}
    prompt = f"Request: {request_text}\n\nMood vocabulary:\n" + ", ".join(name for name, _ in vocabulary)
    try:
        response = llm_client.analyze(prompt, MOOD_SYSTEM)
        picked = llm_client.parse_json_response(response)
    except Exception as e:
        logger.warning("Choosing moods failed, sampling at random: %s", e)
        return [], None
    if not isinstance(picked, list):
        return [], response
    moods = []
    for item in picked:
        name = names.get(str(item).strip().lower()) if isinstance(item, (str, int)) else None
        if name and name not in moods:
            moods.append(name)
    return moods[:8], response


# =============================================================================
# Building the candidate pool
# =============================================================================


def rank_pool(
    pool: list[Any],
    scores: dict[str, float],
    limit: int,
    avoid: set[str] | None = None,
    explore: float = EXPLORE_SHARE,
    rng: random.Random | None = None,
) -> list[Any]:
    """Pick `limit` candidates: mostly the best-scoring tracks (shuffled within ties), plus random ones.

    Tracks in `avoid` (last run of a scheduled playlist) are left out while enough others remain.
    The result is shuffled, so the AI does not read the order as a ranking.
    """
    rng = rng or random.Random()
    if avoid:
        fresh = [t for t in pool if t.rating_key not in avoid]
        if len(fresh) >= min(limit, len(pool)) // 2 and len(fresh) >= 50:
            pool = fresh
        else:
            pool = list(pool)
    if limit <= 0 or len(pool) <= limit:
        picked = list(pool)
        rng.shuffle(picked)
        return picked

    scored = [t for t in pool if scores.get(t.rating_key, 0) > 0]
    want_scored = min(len(scored), int(round(limit * (1 - explore))))
    # Random tie-break inside a score; a small jitter lets close scores mix
    scored.sort(key=lambda t: scores[t.rating_key] + rng.random() * 0.9, reverse=True)
    picked = scored[:want_scored]
    chosen = {t.rating_key for t in picked}
    rest = [t for t in pool if t.rating_key not in chosen]
    picked += rng.sample(rest, min(len(rest), limit - len(picked)))
    rng.shuffle(picked)
    return picked


def seed_neighbour_scores(media_client: Any, seed_key: str) -> dict[str, float]:
    """Score bonus for a seed track's sonic neighbours: 3 for the closest, falling to 1."""
    if not hasattr(media_client, "nearest"):
        return {}
    try:
        neighbours = media_client.nearest(seed_key, limit=SEED_NEIGHBOURS)
    except Exception as e:
        logger.warning("Sonic neighbours of the seed failed: %s", e)
        return {}
    return {key: 1 + 2 * max(0.0, 1 - dist) for key, dist in neighbours}


# =============================================================================
# Ordering for flow
# =============================================================================


def sonic_map(media_client: Any, keys: list[str]) -> tuple[dict[tuple[str, str], float], dict[str, set[str]]]:
    """(known pairwise sonic distances within keys, each track's sonic neighbourhood).

    Plex returns at most ~950 nearest tracks per track (asking for more or further changes nothing), so in a
    big library most pairs in a playlist are not each other's neighbours. Their neighbourhoods still tell how
    close they are: tracks that share many neighbours sit in the same region of Plex' sonic space.
    """
    if not hasattr(media_client, "nearest") or len(keys) < 3:
        return {}, {}
    wanted = set(keys)

    def one(key: str) -> tuple[str, list[tuple[str, float]]]:
        try:
            return key, media_client.nearest(key, limit=FLOW_NEIGHBOURS)
        except Exception:
            return key, []

    out: dict[tuple[str, str], float] = {}
    hoods: dict[str, set[str]] = {}
    with ThreadPoolExecutor(max_workers=FLOW_WORKERS) as pool:
        for key, neighbours in pool.map(one, keys):
            hoods[key] = {other for other, _ in neighbours}
            for other, d in neighbours:
                if other in wanted:
                    out[(key, other)] = out[(other, key)] = min(d, out.get((key, other), d))
    return out, hoods


def sonic_distances(media_client: Any, keys: list[str]) -> dict[tuple[str, str], float]:
    """Known pairwise sonic distances within `keys`."""
    return sonic_map(media_client, keys)[0]


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _distance(
    a: str, b: str, moods: dict[str, list[str]], sonic: dict[tuple[str, str], float],
    hoods: dict[str, set[str]] | None = None,
) -> float:
    """Sonic distance where Plex knows it (< ~0.9); else shared sonic neighbours (0.9-1.5); else moods (1.5-2.5)."""
    if (a, b) in sonic:
        return sonic[(a, b)]
    mood_overlap = _jaccard(set(moods.get(a, ())), set(moods.get(b, ())))
    if hoods:
        shared = _jaccard(hoods.get(a, set()), hoods.get(b, set()))
        if shared > 0:
            # ~0.25 overlap is about as close as two non-neighbours get; moods break near-ties
            return 0.9 + 0.6 * (1 - min(1.0, shared / 0.25)) - 0.05 * mood_overlap
    if not moods.get(a) or not moods.get(b):
        return 2.6
    return 1.5 + (1 - mood_overlap)


def order_by_flow(
    tracks: list[Any], moods: dict[str, list[str]], sonic: dict[tuple[str, str], float] | None = None,
    hoods: dict[str, set[str]] | None = None,
) -> list[Any]:
    """Greedy path from the AI's opener: each next track is the closest remaining one."""
    if len(tracks) < 3 or (not moods and not sonic and not hoods):
        return list(tracks)
    sonic = sonic or {}
    ordered, remaining = [tracks[0]], list(tracks[1:])
    while remaining:
        last = ordered[-1].rating_key
        nxt = min(range(len(remaining)),
                  key=lambda i: (_distance(last, remaining[i].rating_key, moods, sonic, hoods), i))
        ordered.append(remaining.pop(nxt))
    return ordered


def describe(moods: list[str], wanted: list[str], limit: int = 4) -> str:
    """The moods to show the AI next to a track: the wanted ones first."""
    if not moods:
        return ""
    first = [m for m in moods if m in wanted]
    rest = [m for m in moods if m not in wanted]
    return ", ".join((first + rest)[:limit])


def status() -> dict[str, Any]:
    state = mood_sync_state()
    return {
        "moods": state.get("mood_count") or 0,
        "tagged_tracks": state.get("tagged_tracks") or 0,
        "synced_at": state.get("synced_at"),
        "syncing": _sync_lock.locked(),
    }
