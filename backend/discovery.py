"""Fork addition: the weekly discovery mix - a corner of the library you rarely play.

The library's sound vectors (the CLAP vectors, reduced to 128 standardised components in audio._reduced) are grouped
into CLUSTERS sound clusters with k-means. For every cluster we compare how often its tracks were played
(ListenBrainz/Roon listens, all history) with how big it is: a cluster with 4% of the library but 0.5% of the plays
is a corner you have but don't visit. Each week the least-visited cluster that was not used in the last
ROTATION weeks becomes the pool, without the tracks you played in the past year.

Idea from AudioMuse-AI's clustering playlists. The AI still picks and orders within that corner.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from typing import Any

from backend import audio, library_cache, listening

logger = logging.getLogger(__name__)

CLUSTERS = 48
MIN_TRACKS = 150        # a corner needs at least this many unplayed tracks to fill a mix with choice
ROTATION = 6            # weeks before a corner may come back
SAME_CORNER = 0.9       # centroid cosine above this = the same corner (clusters are recomputed after an import)
PLAYED_DAYS = 365


def _ensure(conn) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS discovery_history (
                        at REAL NOT NULL, centroid TEXT NOT NULL, label TEXT)""")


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
    keys = audio._embeddings()[0]
    labels, centroids = kmeans(reduced, CLUSTERS)
    cache["clusters"] = ({k: int(c) for k, c in zip(keys, labels)}, centroids)
    return cache["clusters"]


def _cos(a, b) -> float:
    import numpy as np

    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _recent_centroids() -> list[Any]:
    import numpy as np

    conn = _conn()
    try:
        rows = conn.execute("SELECT centroid FROM discovery_history ORDER BY at DESC LIMIT ?", (ROTATION,)).fetchall()
    finally:
        conn.close()
    return [np.array(json.loads(r[0]), dtype=np.float32) for r in rows]


def choose(pool: list[Any], played: Counter, assign: dict[str, int], centroids, recent: list[Any]) -> dict | None:
    """The least-visited corner: {"cluster", "keys" (unplayed tracks in it), "visit_ratio", ...} or None."""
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
        if any(_cos(centroids[c], r) >= SAME_CORNER for r in recent if len(r) == len(centroids[c])):
            continue
        ratio = (plays[c] / total_plays) / (n / len(in_pool))
        options.append((ratio, -n, c, fresh))
    if not options:
        return None
    ratio, _, c, fresh = min(options)
    return {"cluster": c, "keys": {t.rating_key for t in fresh}, "visit_ratio": round(ratio, 3),
            "cluster_size": size[c], "tracks": fresh}


def describe(tracks: list[Any]) -> str:
    """A line for the AI: what this corner holds (genres, decades, a few artists)."""
    genres = Counter(g for t in tracks for g in (getattr(t, "genres", None) or []))
    decades = Counter(f"{(t.year // 10) * 10}s" for t in tracks if getattr(t, "year", None))
    artists = Counter(t.artist for t in tracks)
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
    corner = choose(pool, played, assign, centroids, _recent_centroids())
    if not corner:
        return pool, {"discovery": "no corner left"}, ""
    text = describe(corner["tracks"])
    if remember:
        conn = _conn()
        try:
            conn.execute("INSERT INTO discovery_history VALUES (?, ?, ?)",
                         (time.time(), json.dumps([round(float(v), 4) for v in centroids[corner["cluster"]]]), text))
            conn.commit()
        finally:
            conn.close()
    info = {"discovery_cluster": corner["cluster"], "discovery_visit_ratio": corner["visit_ratio"],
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


def _create(options: dict[str, Any]) -> None:
    from backend import covers, dayparts, scheduler
    from backend.config import get_current_media_client
    from backend.models import GenerateRequest

    media_client = get_current_media_client()
    if not media_client or not media_client.is_connected():
        raise RuntimeError("media server not connected")
    request = GenerateRequest(
        prompt=options.get("prompt") or DEFAULT_PROMPT, track_count=options.get("track_count", 25),
        seasonal="off", max_tracks_to_ai=options.get("max_tracks_to_ai", 1000), discovery=True,
    ).model_dump(exclude={"seed_track", "additional_notes"})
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
