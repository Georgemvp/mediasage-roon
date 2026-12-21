"""Fork addition: the weekly discovery mix - a corner of the library you rarely play.

The library's sound vectors (the CLAP vectors, reduced to 128 standardised components in audio._reduced) are grouped
into CLUSTERS sound clusters with k-means. For every cluster we compare how often its tracks were played
(ListenBrainz/Roon listens, all history) with how big it is: a cluster with 4% of the library but 0.5% of the plays
is a corner you have but don't visit. Each week, of the clusters visited VISITS times their size
and not used in the last ROTATION weeks, the one closest to your taste (play-weighted centroid) becomes the pool,
without the tracks you played in the past year. Week by week the mix moves further out.

Idea from AudioMuse-AI's clustering playlists. The AI still picks and orders within that corner.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from typing import Any

from backend import audio, library_cache, listening

logger = logging.getLogger(__name__)

CLUSTERS = 48
MIN_TRACKS = 150        # a corner needs at least this many unplayed tracks to fill a mix with choice
ROTATION = 6            # weeks before a corner may come back
SAME_CORNER = 0.5       # share of a corner's tracks in a recent corner = the same corner (clusters are recomputed
                        # after an import, so their numbers change)
PLAYED_DAYS = 365
VISITS = (0.05, 0.5)    # rarely visited: 5-50% of the plays its size would suggest. Below 5% (on 2026-12-21: opera
                        # excerpts, intros, fragments) nothing in it ever appealed; above 50% it is not a discovery
REMEMBER = 400          # tracks per corner kept to recognise it later


def _ensure(conn) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS discovery_history (
                        at REAL NOT NULL, centroid TEXT NOT NULL, label TEXT)""")   # centroid: member keys (JSON)


def _conn():
    conn = library_cache.ensure_db_initialized()
    _ensure(conn)
    return conn


def kmeans(x, k: int, iterations: int = 15, seed: int = 3):
    """Plain k-means (k-means++ start) on rows of x. Returns (labels, centroids)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = len(x)
    centroids = [x[rng.integers(n)]]
    dist = ((x - centroids[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        probs = dist / dist.sum() if dist.sum() > 0 else None
        c = x[rng.choice(n, p=probs)]
        centroids.append(c)
        dist = np.minimum(dist, ((x - c) ** 2).sum(axis=1))
    centroids = np.array(centroids, dtype=np.float32)
    sq = (x ** 2).sum(axis=1)[:, None]
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iterations):
        d = sq - 2 * x @ centroids.T + (centroids ** 2).sum(axis=1)[None, :]
        labels = d.argmin(axis=1)
        for j in range(k):
            members = x[labels == j]
            if len(members):
                centroids[j] = members.mean(axis=0)
    return labels, centroids


def clusters() -> tuple[dict[str, int], Any] | None:
    """rating_key -> cluster, and the centroids; cached with the sound vectors (until the next import)."""
    cache = audio._emb_cache
    if "clusters" in cache:
        return cache["clusters"]
    reduced = audio._reduced()
    if reduced is None:
        return None
    import numpy as np

    keys, matrix, _, _ = audio._embeddings()
    labels, _ = kmeans(reduced, CLUSTERS)
    # Centroids in the original sound space (unit vectors, cosine means something there); in the standardised
    # reduction all centroids were near-orthogonal (cosine <= 0.22) and "closest to your taste" said nothing
    centroids = np.zeros((CLUSTERS, matrix.shape[1]), dtype=np.float32)
    for c in range(CLUSTERS):
        members = matrix[labels == c]
        if len(members):
            centroids[c] = members.mean(axis=0)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-9)
    cache["clusters"] = ({k: int(c) for k, c in zip(keys, labels)}, centroids)
    return cache["clusters"]


def _cos(a, b) -> float:
    import numpy as np

    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _recent_corners() -> list[set[str]]:
    conn = _conn()
    try:
        rows = conn.execute("SELECT centroid FROM discovery_history ORDER BY at DESC LIMIT ?", (ROTATION,)).fetchall()
    finally:
        conn.close()
    out = []
    for (raw,) in rows:
        try:
            keys = json.loads(raw)
        except ValueError:
            continue
        if keys and isinstance(keys[0], str):
            out.append(set(keys))
    return out


def history(limit: int = ROTATION) -> list[dict[str, Any]]:
    """The corners of the last weeks, newest first: when, and what the AI was told the corner holds."""
    conn = _conn()
    try:
        rows = conn.execute("SELECT at, label FROM discovery_history ORDER BY at DESC LIMIT ?", (limit,)).fetchall()
    finally:
        conn.close()
    return [{"at": at, "description": label or ""} for at, label in rows]


def choose(pool: list[Any], played: Counter, assign: dict[str, int], centroids, recent: list[set[str]]) -> dict | None:
    """A corner you hardly visit, nearest your taste: {"cluster", "keys" (unplayed tracks in it), "visit_ratio",
    ...} or None."""
    import numpy as np

    in_pool = [t for t in pool if t.rating_key in assign]
    total_plays = sum(played[t.rating_key] for t in in_pool) or 1
    size: Counter = Counter(assign[t.rating_key] for t in in_pool)
    plays: Counter = Counter()
    for t in in_pool:
        plays[assign[t.rating_key]] += played[t.rating_key]
    options = []
    for c, n in size.items():
        fresh = [t for t in in_pool if assign[t.rating_key] == c and not played[t.rating_key]]
        if len(fresh) < MIN_TRACKS:
            continue
        members = {t.rating_key for t in in_pool if assign[t.rating_key] == c}
        if any(len(members & r) >= SAME_CORNER * min(len(members), len(r)) for r in recent if r):
            continue
        ratio = (plays[c] / total_plays) / (n / len(in_pool))
        if VISITS[0] <= ratio <= VISITS[1]:
            options.append((ratio, c, fresh))
    if not options:
        return None
    # Of the corners you hardly visit, the one closest to what you do play: discovery with a way in.
    # (On 2026-12-21 the least visited corner was opera excerpts, never played - too far to enjoy as a mix.)
    weights = np.array([plays[c] for c in range(len(centroids))], dtype=np.float32)
    taste = (weights[:, None] * centroids).sum(axis=0) if weights.sum() else None
    if taste is not None:
        ratio, c, fresh = max(options, key=lambda o: (_cos(centroids[o[1]], taste), -o[0]))
        closeness = round(_cos(centroids[c], taste), 3)
    else:
        ratio, c, fresh = min(options, key=lambda o: o[0])
        closeness = None
    return {"cluster": c, "keys": {t.rating_key for t in fresh}, "visit_ratio": round(ratio, 3),
            "cluster_size": size[c], "tracks": fresh, "taste_closeness": closeness}


def describe(tracks: list[Any]) -> str:
    """A line for the AI: what this corner holds (genres, decades, a few artists)."""
    genres = Counter(g for t in tracks for g in (getattr(t, "genres", None) or []))
    decades = Counter(f"{(t.year // 10) * 10}s" for t in tracks if getattr(t, "year", None))
    names = (re.split(r"[;,]| & ", t.artist)[0].strip() for t in tracks if t.artist)
    artists = Counter(n for n in names if n and n.lower() not in ("various artists", "various"))
    parts = []
    if genres:
        parts.append("genres " + ", ".join(g for g, _ in genres.most_common(6)))
    if decades:
        parts.append("mostly " + ", ".join(d for d, _ in decades.most_common(3)))
    if artists:
        parts.append("artists such as " + ", ".join(a for a, _ in artists.most_common(8)))
    return "; ".join(parts)


def restrict(pool: list[Any], remember: bool = True) -> tuple[list[Any], dict[str, Any], str]:
    """The pool narrowed to this week's corner. Returns (pool, log info, text for the AI). Falls back to the whole
    pool when there is no sound data or no corner big enough."""
    found = clusters()
    if not found:
        return pool, {"discovery": "no sound clusters"}, ""
    assign, centroids = found
    since = int(time.time()) - PLAYED_DAYS * 86400
    played = Counter(rk for _, rk, *_ in listening._listens(since) if rk)
    corner = choose(pool, played, assign, centroids, _recent_corners())
    if not corner:
        return pool, {"discovery": "no corner left"}, ""
    text = describe(corner["tracks"])
    if remember:
        conn = _conn()
        try:
            members = sorted(k for k, c in assign.items() if c == corner["cluster"])
            sample = members[:: max(1, len(members) // REMEMBER)][:REMEMBER]
            conn.execute("INSERT INTO discovery_history VALUES (?, ?, ?)", (time.time(), json.dumps(sample), text))
            conn.commit()
        finally:
            conn.close()
    info = {"discovery_cluster": corner["cluster"], "discovery_visit_ratio": corner["visit_ratio"],
            "discovery_taste_closeness": corner["taste_closeness"],
            "discovery_size": corner["cluster_size"], "discovery_fresh": len(corner["keys"])}
    logger.info("Discovery: corner %d, %d unplayed of %d tracks, visited %.2fx its size (%s)", corner["cluster"],
                len(corner["keys"]), corner["cluster_size"], corner["visit_ratio"], text)
    return [t for t in pool if t.rating_key in corner["keys"]], info, text


DEFAULT_PROMPT = ("Ontdekkingsmix: muziek uit een hoek van mijn bibliotheek die ik zelden draai. "
                  "Laat me horen wat daar te ontdekken valt, met een paar toegankelijke nummers als opstap.")


# =============================================================================
# Creating the weekly playlist (like the rolling daypart playlist, backend/dayparts.py)
# =============================================================================

import threading  # noqa: E402

DEFAULT_TITLE = "Ontdekkingsmix"
_lock = threading.Lock()
_state: dict[str, Any] = {"running": False, "error": None, "finished_at": None}


def state() -> dict[str, Any]:
    return dict(_state)


def _request(options: dict[str, Any]) -> dict[str, Any]:
    from backend.models import GenerateRequest

    return GenerateRequest(
        prompt=options.get("prompt") or DEFAULT_PROMPT, genres=[], decades=[],
        track_count=options.get("track_count", 25), seasonal="off",
        max_tracks_to_ai=options.get("max_tracks_to_ai", 1000), discovery=True,
    ).model_dump(exclude={"seed_track", "additional_notes"})


def _create(options: dict[str, Any]) -> None:
    from backend import covers, dayparts, scheduler
    from backend.config import get_current_media_client

    media_client = get_current_media_client()
    if not media_client or not media_client.is_connected():
        raise RuntimeError("media server not connected")
    request = _request(options)
    keys, narrative, cost, _ = dayparts._generate(request)
    name = (options.get("title") or DEFAULT_TITLE).strip()
    saved = media_client.create_playlist(name, keys, narrative)
    if not saved.get("success"):
        raise RuntimeError(saved.get("error") or "saving the playlist failed")
    try:
        covers.update(media_client, str(saved.get("playlist_id")), keys, name, "")
    except Exception as e:
        logger.warning("Cover for the discovery playlist failed: %s", e)
    scheduler.create_schedule(
        playlist_id=str(saved["playlist_id"]), playlist_title=name, server_id=media_client.get_machine_identifier(),
        request=request, frequency="weekly", hour=options.get("hour", 7), weekday=options.get("weekday", 4),
        tz_name=options.get("timezone", "Europe/Amsterdam"), cost_per_run=cost,
    )


def create_weekly(options: dict[str, Any]) -> bool:
    """Make the weekly discovery playlist in the background. False if one is being made."""
    if not _lock.acquire(blocking=False):
        return False
    _state.update(running=True, error=None, finished_at=None)

    def work():
        try:
            _create(options)
        except Exception as e:
            logger.exception("Creating the discovery playlist failed")
            _state["error"] = str(e)[:300]
        finally:
            _state.update(running=False, finished_at=time.time())
            _lock.release()

    threading.Thread(target=work, name="discovery-playlist", daemon=True).start()
    return True
