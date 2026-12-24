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

from backend import audio, library_cache

logger = logging.getLogger(__name__)

MOOD_SYNC_EVERY_S = 20 * 3600     # re-read moods at most this often (after syncs / at start)
SQL_CHUNK = 900                   # SQLite parameter limit is 999
EXPLORE_SHARE = 0.25              # part of the pool that is random, so playlists don't calcify
SEED_NEIGHBOURS = 600
FLOW_NEIGHBOURS = 1000
LIGHT_NEIGHBOURS = 150           # for tracks with an analyzer sound vector: only Plex' closest ones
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
        CREATE TABLE IF NOT EXISTS audio_tags (
            rating_key TEXT NOT NULL,
            tag TEXT NOT NULL,
            PRIMARY KEY (rating_key, tag)
        );
        -- Plex moods plus the audio analyzer's descriptive tags (backend/audio.py), read as one vocabulary
        CREATE VIEW IF NOT EXISTS all_moods AS
            SELECT rating_key, mood FROM track_moods
            UNION SELECT rating_key, tag AS mood FROM audio_tags;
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
        return conn.execute("SELECT 1 FROM all_moods LIMIT 1").fetchone() is not None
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
                f"SELECT rating_key, mood FROM all_moods WHERE rating_key IN ({marks}) ORDER BY mood", chunk
            ):
                out.setdefault(row[0], []).append(row[1])
        return out
    finally:
        conn.close()


def plex_moods() -> dict[str, set[str]]:
    """Plex's own mood tags per track (not the analyzer's guesses): the ground truth the sound model learns from."""
    conn = _conn()
    try:
        out: dict[str, set[str]] = {}
        for rk, mood in conn.execute("SELECT rating_key, mood FROM track_moods"):
            out.setdefault(rk, set()).add(mood)
        return out
    finally:
        conn.close()


def mood_vocabulary() -> list[tuple[str, int]]:
    """(mood, track count), most common first."""
    conn = _conn()
    try:
        return [
            (row[0], row[1])
            for row in conn.execute("SELECT mood, COUNT(*) AS n FROM all_moods GROUP BY mood ORDER BY n DESC, mood")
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
                f"SELECT rating_key, COUNT(*) FROM all_moods WHERE mood IN ({marks}) GROUP BY rating_key", moods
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
    explore_weights: dict[str, float] | None = None,
) -> list[Any]:
    """Pick `limit` candidates: mostly the best-scoring tracks (shuffled within ties), plus random ones.

    With `explore_weights` (0-1 per track, see taste.ranks) the random part leans towards the edge of the listener's
    taste instead of the whole library; a track without a weight still has a small chance.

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
    # Random tie-break inside a score; reduced jitter (0.45) keeps strong signals like LB recs decisive
    scored.sort(key=lambda t: scores[t.rating_key] + rng.random() * 0.45, reverse=True)
    picked = scored[:want_scored]
    chosen = {t.rating_key for t in picked}
    rest = [t for t in pool if t.rating_key not in chosen]
    want_random = min(len(rest), limit - len(picked))
    if explore_weights:
        # Weighted sampling without replacement (Efraimidis-Spirakis)
        rest.sort(key=lambda t: rng.random() ** (1 / max(explore_weights.get(t.rating_key, 0.0), 0.03)), reverse=True)
        picked += rest[:want_random]
    else:
        picked += rng.sample(rest, want_random)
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


def sonic_map(
    media_client: Any, keys: list[str], light: set[str] | None = None,
) -> tuple[dict[tuple[str, str], float], dict[str, set[str]]]:
    """(known pairwise sonic distances within keys, each track's sonic neighbourhood).

    Plex returns at most ~950 nearest tracks per track (asking for more or further changes nothing), so in a
    big library most pairs in a playlist are not each other's neighbours. Their neighbourhoods still tell how
    close they are: tracks that share many neighbours sit in the same region of Plex' sonic space.
    Tracks in `light` have an analyzer sound vector, so only their closest neighbours are fetched (a
    1000-neighbour request costs ~1 s, 150 about 0.05 s).
    """
    if not hasattr(media_client, "nearest") or len(keys) < 3:
        return {}, {}
    wanted = set(keys)

    def one(key: str) -> tuple[str, list[tuple[str, float]]]:
        try:
            limit = LIGHT_NEIGHBOURS if light and key in light else FLOW_NEIGHBOURS
            return key, media_client.nearest(key, limit=limit)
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
    hoods: dict[str, set[str]] | None = None, emb: dict[tuple[str, str], float] | None = None,
) -> float:
    """How different two tracks sound, best source first.

    Plex sonic distance (< ~0.9) and the audio analyzer's CLAP distance (random pair ~1.2) where known,
    averaged when both are; else shared Plex neighbours (0.9-1.5); else moods (1.5-2.5).
    """
    d_plex = sonic.get((a, b))
    d_emb = emb.get((a, b)) if emb else None
    if d_plex is not None and d_emb is not None:
        return 0.5 * (d_plex + min(d_emb, 1.5))
    if d_plex is not None:
        return d_plex
    if d_emb is not None:
        return min(d_emb, 2.0)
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
    hoods: dict[str, set[str]] | None = None, emb: dict[tuple[str, str], float] | None = None,
    feats: dict[str, dict] | None = None, arc: str | None = None, wave: float = 0.0,
) -> list[Any]:
    """Flow optimization: CLAP/Plex distance + Camelot/BPM/energy transitions + hybrid energy arc
    + integrated artist-spacing penalty, refined with single-track relocations and 2-opt reversals."""
    if len(tracks) < 3 or (not moods and not sonic and not hoods and not emb and not feats):
        return list(tracks)
    sonic = sonic or {}
    feats = feats or {}
    raw_energy = {k: f["energy"] for k, f in feats.items()
                  if f.get("energy") is not None and k in {t.rating_key for t in tracks}}
    erank = audio.energy_rank(raw_energy)
    # Hybrid energy target: 50% absolute energy + 50% within-playlist rank so calm lists aren't falsely stretched
    ehybrid = {k: 0.5 * raw_energy[k] + 0.5 * erank[k] for k in erank}
    use_arc = arc in audio.ARCS and len(ehybrid) >= max(3, len(tracks) // 2)
    n = len(tracks)

    def arc_cost(key: str, position: int) -> float:
        if not use_arc or key not in ehybrid:
            return 0.0
        return audio.ARC_WEIGHT * abs(ehybrid[key] - audio.wave_target(arc, position / max(n - 1, 1), position, wave))

    keys = [t.rating_key for t in tracks]
    artists = [audio.primary_artist(getattr(t, "artist", "") or "") for t in tracks]
    multi_artist = len(set(a for a in artists if a)) > 1
    step = [[0.0 if i == j else _distance(a, b, moods, sonic, hoods, emb)
             + (0.0 if wave > 0.15 else audio.transition_penalty(feats.get(a), feats.get(b)))
             + (2.5 if multi_artist and artists[i] and artists[i] == artists[j] else 0.0)
             for j, b in enumerate(keys)]
            for i, a in enumerate(keys)]
    fit = [[arc_cost(k, p) for p in range(n)] for k in keys]

    def total(order: list[int]) -> float:
        cost = (sum(fit[i][p] for p, i in enumerate(order))
                + sum(step[a][b] for a, b in zip(order, order[1:])))
        if multi_artist:
            for a, c in zip(order, order[2:]):
                if artists[a] and artists[a] == artists[c]:
                    cost += 0.6
        return cost

    # Greedy start: each next track is the cheapest step from the last one
    remaining = list(range(n))
    first = min(remaining, key=lambda i: (fit[i][0] + 0.01 * i)) if use_arc else 0
    order = [first]
    remaining.remove(first)
    while remaining:
        last, position = order[-1], len(order)
        nxt = min(remaining, key=lambda i: (step[last][i] + fit[i][position], i))
        order.append(nxt)
        remaining.remove(nxt)

    # Local search: single-track relocations + 2-opt segment reversals
    lo = 0 if use_arc else 1
    best = total(order)
    for _ in range(20):
        improved = False
        for i in range(lo, n):
            for j in range(lo, n):
                if i == j:
                    continue
                trial = order[:i] + order[i + 1:]
                trial.insert(j, order[i])
                cost = total(trial)
                if cost < best - 1e-9:
                    order, best, improved = trial, cost, True
        for i in range(lo, n - 1):
            for j in range(i + 2, n + 1):
                trial = order[:i] + order[i:j][::-1] + order[j:]
                cost = total(trial)
                if cost < best - 1e-9:
                    order, best, improved = trial, cost, True
        if not improved:
            break
    return [tracks[i] for i in order]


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
