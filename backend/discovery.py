"""Fork addition: the weekly discovery mix - a corner of the library you rarely play.

The library's sound vectors (un-whitened L2-normalized 128-d CLAP PCA components from audio._pca_unit)
are grouped into CLUSTERS sound clusters with fast vectorized spherical k-means (subsampled for large
libraries, cached in SQLite until the next audio import). For every cluster we compare how often its
tracks were played (ListenBrainz/Roon listens) with how big it is: a cluster with 4% of the library
but 0.5% of the plays is a corner you have but don't visit. Each week, of the clusters visited VISITS
times their size and not used in the last ROTATION weeks, the one closest to your taste becomes the
pool, without the tracks you played in the past year. Week by week the mix moves further out.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter, defaultdict
from typing import Any

from backend import audio, library_cache, listening

logger = logging.getLogger(__name__)

CLUSTERS = 48
MIN_TRACKS = 150        # a corner needs at least this many unplayed tracks to fill a mix with choice
ROTATION = 6            # weeks before a corner may come back
SAME_CORNER = 0.5       # share of a corner's tracks in a recent corner = the same corner
PLAYED_DAYS = 365
VISITS = (0.05, 0.5)    # rarely visited: 5-50% of the plays its size would suggest
REMEMBER = 400          # tracks per corner kept to recognise it later
SUBSAMPLE = 20000       # fit centroids on a subsample for speed when library exceeds 25k tracks

_cluster_lock = threading.Lock()
_ensured_dbs: set[str] = set()


def _ensure(conn) -> None:
    key = str(library_cache.DB_PATH)
    if key in _ensured_dbs:
        return
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS discovery_history (
            at REAL NOT NULL, centroid TEXT NOT NULL, label TEXT
        );
        CREATE TABLE IF NOT EXISTS discovery_clusters (
            rating_key TEXT PRIMARY KEY,
            cluster INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS discovery_centroids (
            cluster INTEGER PRIMARY KEY,
            vector BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS discovery_meta (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            synced_at TEXT,
            n_tracks INTEGER,
            k INTEGER
        );
    """)
    _ensured_dbs.add(key)


def _conn():
    conn = library_cache.ensure_db_initialized()
    _ensure(conn)
    return conn


def _audio_synced_at() -> str | None:
    try:
        st = audio.status()
        return f"{st.get('synced_at')}|{st.get('embedded')}"
    except Exception:
        return None


def kmeans(x, k: int, iterations: int = 15, seed: int = 3, spherical: bool = False):
    """Fast vectorized k-means (k-means++ start) using BLAS matmul and single-pass centroid updates."""
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((k, x.shape[1] if x.ndim == 2 else 0), dtype=np.float32)
    k = min(k, n)
    rng = np.random.default_rng(seed)
    sq = (x * x).sum(axis=1)

    # k-means++ initialization using BLAS sgemv (no O(N*D) temporary arrays)
    first = int(rng.integers(n))
    centroids = np.empty((k, x.shape[1]), dtype=np.float32)
    centroids[0] = x[first]
    dist = np.maximum(0.0, sq - 2.0 * (x @ centroids[0]) + float(centroids[0] @ centroids[0]))
    for i in range(1, k):
        total = float(dist.sum())
        if total > 0:
            probs = dist / total
            nxt = int(rng.choice(n, p=probs))
        else:
            nxt = int(rng.integers(n))
        c = x[nxt]
        centroids[i] = c
        d_new = np.maximum(0.0, sq - 2.0 * (x @ c) + float(c @ c))
        np.minimum(dist, d_new, out=dist)

    labels = np.zeros(n, dtype=np.int32)
    prev_labels = None
    for _ in range(iterations):
        # Fix operator precedence: multiply centroids (k x D) by 2 instead of copying x (N x D)
        c_sq = (centroids * centroids).sum(axis=1)
        d = sq[:, None] - x @ (2.0 * centroids.T) + c_sq[None, :]
        labels = np.argmin(d, axis=1).astype(np.int32)
        if prev_labels is not None and np.array_equal(labels, prev_labels):
            break
        prev_labels = labels

        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, x)
        non_empty = counts > 0
        centroids[non_empty] = sums[non_empty] / counts[non_empty, None]
        if not np.all(non_empty):
            # Re-seed empty clusters from the farthest points
            min_d = d[np.arange(n), labels]
            farthest = np.argsort(-min_d)
            fi = 0
            for j in np.flatnonzero(~non_empty):
                centroids[j] = x[farthest[fi % n]]
                fi += 1
        if spherical:
            norms = np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), np.float32(1e-9))
            centroids /= norms
    return labels, centroids


def _load_cached_clusters(expected_sig: str | None) -> tuple[dict[str, int], Any] | None:
    import numpy as np

    if not expected_sig:
        return None
    try:
        conn = _conn()
        try:
            meta = conn.execute("SELECT synced_at, n_tracks, k FROM discovery_meta WHERE id = 1").fetchone()
            if not meta or meta[0] != expected_sig or meta[2] != CLUSTERS:
                return None
            assign = {rk: int(c) for rk, c in conn.execute("SELECT rating_key, cluster FROM discovery_clusters")}
            c_rows = conn.execute("SELECT cluster, vector FROM discovery_centroids ORDER BY cluster").fetchall()
            if not assign or len(c_rows) != CLUSTERS:
                return None
            centroids = np.vstack([np.frombuffer(v, dtype="<f4") for _, v in c_rows]).astype(np.float32)
            return assign, centroids
        finally:
            conn.close()
    except Exception as e:
        logger.debug("Discovery cluster cache read skipped: %s", e)
        return None


def _save_cached_clusters(sig: str | None, assign: dict[str, int], centroids) -> None:
    if not sig:
        return
    try:
        conn = _conn()
        try:
            conn.execute("DELETE FROM discovery_clusters")
            conn.execute("DELETE FROM discovery_centroids")
            conn.executemany("INSERT INTO discovery_clusters (rating_key, cluster) VALUES (?, ?)", assign.items())
            conn.executemany(
                "INSERT INTO discovery_centroids (cluster, vector) VALUES (?, ?)",
                [(j, centroids[j].astype("<f4").tobytes()) for j in range(len(centroids))],
            )
            conn.execute(
                "INSERT OR REPLACE INTO discovery_meta (id, synced_at, n_tracks, k) VALUES (1, ?, ?, ?)",
                (sig, len(assign), len(centroids)),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        logger.warning("Discovery cluster cache write failed: %s", e)


def clusters() -> tuple[dict[str, int], Any] | None:
    """rating_key -> cluster, and the 512-d unit centroids; cached in memory and SQLite."""
    cache = audio._emb_cache
    if "clusters" in cache:
        return cache["clusters"]
    with _cluster_lock:
        if "clusters" in cache:
            return cache["clusters"]
        sig = _audio_synced_at()
        disk = _load_cached_clusters(sig)
        if disk is not None:
            cache["clusters"] = disk
            return disk

        # Prefer un-whitened L2-normalized PCA (spherical k-means) so noise PCs do not distort clusters
        vecs = audio._pca_unit() if hasattr(audio, "_pca_unit") else audio._reduced()
        if vecs is None:
            return None
        import numpy as np

        keys, matrix, _, _ = audio._embeddings()
        n = len(vecs)
        if n > 25000:
            rng = np.random.default_rng(3)
            sample = vecs[rng.choice(n, SUBSAMPLE, replace=False)]
            _, small_centroids = kmeans(sample, CLUSTERS, iterations=15, seed=3, spherical=True)
            # Single-pass assignment across full library
            sims = vecs @ small_centroids.T
            labels = np.argmax(sims, axis=1).astype(np.int32)
        else:
            labels, _ = kmeans(vecs, CLUSTERS, iterations=15, seed=3, spherical=True)

        # Single-pass 512-d centroid calculation via np.add.at (no 48x boolean-mask copies of 156 MB matrix)
        centroids = np.zeros((CLUSTERS, matrix.shape[1]), dtype=np.float32)
        np.add.at(centroids, labels, matrix)
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), np.float32(1e-9))

        result = ({k: int(c) for k, c in zip(keys, labels)}, centroids)
        cache["clusters"] = result
        _save_cached_clusters(sig, result[0], result[1])
        return result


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
    """A corner you hardly visit, nearest your taste. Single O(N) grouping pass."""
    import numpy as np

    by_cluster: dict[int, list[Any]] = defaultdict(list)
    plays: Counter = Counter()
    total_in_pool = 0
    total_plays = 0
    for t in pool:
        c = assign.get(t.rating_key)
        if c is None:
            continue
        by_cluster[c].append(t)
        p = played[t.rating_key]
        plays[c] += p
        total_plays += p
        total_in_pool += 1
    if not total_in_pool:
        return None
    total_plays = total_plays or 1

    options = []
    for c, cluster_tracks in by_cluster.items():
        n = len(cluster_tracks)
        fresh = [t for t in cluster_tracks if not played[t.rating_key]]
        if len(fresh) < MIN_TRACKS:
            continue
        members = {t.rating_key for t in cluster_tracks}
        if any(len(members & r) >= SAME_CORNER * min(len(members), len(r)) for r in recent if r):
            continue
        ratio = (plays[c] / total_plays) / (n / total_in_pool)
        if VISITS[0] <= ratio <= VISITS[1]:
            options.append((ratio, c, fresh, n))
    if not options:
        return None

    weights = np.array([plays[c] for c in range(len(centroids))], dtype=np.float32)
    taste = (weights[:, None] * centroids).sum(axis=0) if weights.sum() else None
    if taste is not None:
        ratio, c, fresh, cluster_size = max(options, key=lambda o: (_cos(centroids[o[1]], taste), -o[0]))
        closeness = round(_cos(centroids[c], taste), 3)
    else:
        ratio, c, fresh, cluster_size = min(options, key=lambda o: o[0])
        closeness = None
    return {"cluster": c, "keys": {t.rating_key for t in fresh}, "visit_ratio": round(ratio, 3),
            "cluster_size": cluster_size, "tracks": fresh, "taste_closeness": closeness}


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
    """The pool narrowed to this week's corner. Includes both ListenBrainz and Roon plays."""
    found = clusters()
    if not found:
        return pool, {"discovery": "no sound clusters"}, ""
    assign, centroids = found
    since = int(time.time()) - PLAYED_DAYS * 86400
    played = Counter(rk for _, rk, *_ in listening._listens(since) if rk)
    try:
        from backend import roon_plays

        for _, rk, outcome, *_ in roon_plays.plays(since):
            if rk and outcome in ("completed", "heard"):
                played[rk] += 1
    except Exception as e:
        logger.debug("Roon plays skipped for discovery: %s", e)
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
