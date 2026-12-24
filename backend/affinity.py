"""Fork addition: taste beyond sound - what you will want to hear next, learned from your own history.

backend/taste.py learned which *sound* you play. Walked back over 22 moments in 2026, its 2,000 best held 11% of the
songs really played in the following two weeks; with artist, album, genre, era and popularity next to the sound it is
30% (AUC 0.74 -> 0.81, better in all 22). For songs never heard before 9% -> 15%, better in 14 of the 22.

How it learns by itself: at each of the last WINDOWS moments, two weeks apart, it works out what was known then
(the features) and what you played in the two weeks after (the answer). A small logistic model learns from those
how much each feature says about you; the weights are not chosen by hand and shift as your listening shifts.
The last TEST_WINDOWS moments first serve as a check against the sound-only model: it is used only if it wins.

Tried in the same backtest and left out because they added nothing: preferences per daypart, what was played
earlier the same day, how recently an album was added, ListenBrainz' similar artists, and a separate model for
songs never heard before.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from backend import audio, library_cache, listening

logger = logging.getLogger(__name__)

STEP_DAYS = 14            # length of a window: predict this many days ahead
WINDOWS = 6               # windows the weights are learned from
TEST_WINDOWS = 3          # newest windows used to check it against the sound-only model
MIN_WINDOW_PLAYS = 10     # a window with fewer different songs teaches nothing (a holiday)
MIN_WINDOWS = 3
SOUND_DAYS = 730          # history the long-term sound model learns from
SOUND_NOW_DAYS = 60.0     # decay of the "lately" sound model
MIN_SOUND_PLAYS = 50
NEGATIVES = 6000          # library tracks per window as "not played"
RIDGE = 3.0
TOP = 2000                # recall is measured in as many tracks as the AI gets to see

FEATURES = ("sound", "sound_now", "artist_21", "artist_180", "artist_900", "album_180", "album_900",
            "own_180", "own_900", "genre", "era", "popularity")
SKIP_ARTIST = 0.3         # lowers every track of an artist you skip more often than you finish
SKIP_TRACK = 0.6

_cache: dict[str, Any] = {}
_lock = threading.Lock()


def _codes(values: list[Any]):
    import numpy as np

    seen: dict[Any, int] = {}
    return np.array([seen.setdefault(v, len(seen)) for v in values], dtype=np.int32), len(seen)


def _library(keys: list[str], signature: Any = None) -> dict[str, Any] | None:
    """Per sound-vector row: artist, album, song, genres, era and popularity as numbers. Cached per library sync."""
    import numpy as np

    with _lock:
        if signature is not None and _cache.get("signature") == signature:
            return _cache["library"]
    conn = library_cache.ensure_db_initialized()
    try:
        meta = {r[0]: tuple(r)[1:] for r in conn.execute(
            "SELECT rating_key, artist, title, parent_rating_key, year, primary_artist, norm_title FROM tracks")}
        index = {k: i for i, k in enumerate(keys)}
        pairs = [(index[k], g) for k, g in conn.execute("SELECT rating_key, genre FROM track_genres") if k in index]
        popularity = {k: v for k, v in conn.execute(
            "SELECT rating_key, popularity FROM audio_features WHERE popularity IS NOT NULL")}
    finally:
        conn.close()
    if sum(1 for k in keys if k in meta) < 0.5 * max(1, len(keys)):
        return None
    empty = ("", "", None, None, None, None)
    rows = [meta.get(k, empty) for k in keys]
    artists = [r[4] or audio.primary_artist(r[0] or "") for r in rows]
    titles = [r[5] or audio.norm_title(r[1] or "") for r in rows]
    n = len(keys)
    artist, n_artists = _codes([a or f"?{i}" for i, a in enumerate(artists)])
    album, n_albums = _codes([r[2] or f"?{k}" for r, k in zip(rows, keys)])
    song, n_songs = _codes([(a, t) if t else k for a, t, k in zip(artists, titles, keys)])
    genre_code, n_genres = _codes([g for _, g in pairs])
    genre_row = np.array([i for i, _ in pairs], dtype=np.int32)
    pop = np.array([float(popularity.get(k) or 0.0) for k in keys])
    library = {
        "n": n, "artist": artist, "n_artists": n_artists, "album": album, "n_albums": n_albums,
        "song": song, "n_songs": n_songs, "genre_row": genre_row, "genre_code": genre_code, "n_genres": n_genres,
        "genre_size": np.bincount(genre_code, minlength=n_genres).astype(float) if n_genres else np.zeros(0),
        "genre_count": np.maximum(np.bincount(genre_row, minlength=n) if len(genre_row) else np.zeros(n), 1),
        "era": np.array([min(18, max(0, ((r[3] or 1940) - 1940) // 5)) for r in rows], dtype=np.int32),
        "popularity": pop / max(float(pop.max()) if n else 0.0, 1.0),
    }
    if signature is not None:
        with _lock:
            _cache.update(signature=signature, library=library)
    return library


def _sound(vecs, rows, weights, skipped):
    """Which sound you play against a sample of the library; skipped tracks count as a firm no."""
    import numpy as np

    n = len(vecs)
    count = np.bincount(rows, weights, minlength=n)
    if len(skipped):
        count[skipped] = 0.0
    pos = np.flatnonzero(count)
    if len(pos) < MIN_SOUND_PLAYS:
        return np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(7)
    neg = np.setdiff1d(rng.choice(n, min(30000, 6 * len(pos), n), replace=False), np.r_[pos, skipped])
    pos_w = np.clip(np.log1p(count[pos]) / np.log(2), 0.05, 3.0)
    base = float(pos_w.mean())
    X = np.r_[vecs[pos], vecs[neg], vecs[skipped]].astype(float)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg) + len(skipped))]
    w = audio._logistic(X, y, lam=10.0, sample_weight=np.r_[pos_w, np.full(len(neg), base),
                                                            np.full(len(skipped), 3.0 * base)])
    return (vecs @ w[:-1].astype(np.float32) + np.float32(w[-1])).astype(np.float32)


def features(cut: float, lib: dict[str, Any], vecs, times, rows, skip_times=None, skip_rows=None) -> dict[str, Any]:
    """Every feature as it was known at `cut`: nothing played or skipped later may leak in."""
    import numpy as np

    n = lib["n"]
    known = times <= cut
    t, r = times[known], rows[known]
    age = (cut - t) / 86400.0
    skipped = np.zeros(0, dtype=int)
    if skip_rows is not None and len(skip_rows):
        skipped = np.unique(skip_rows[skip_times <= cut]).astype(int)
    out: dict[str, Any] = {}
    recent = age <= SOUND_DAYS
    out["sound"] = _sound(vecs, r[recent], np.ones(int(recent.sum())), skipped)
    out["sound_now"] = _sound(vecs, r[recent], np.exp(-age[recent] / SOUND_NOW_DAYS), skipped)
    for tau in (21, 180, 900):
        own = np.bincount(r, np.exp(-age / tau), minlength=n)
        song = np.bincount(lib["song"], own, minlength=lib["n_songs"])[lib["song"]]
        # Without the track itself: otherwise "you play this artist" only repeats "you played this track"
        artist = np.bincount(lib["artist"], own, minlength=lib["n_artists"])[lib["artist"]] - song
        out[f"artist_{tau}"] = np.log1p(np.maximum(artist, 0.0))
        if tau > 21:
            album = np.bincount(lib["album"], own, minlength=lib["n_albums"])[lib["album"]] - own
            out[f"album_{tau}"] = np.log1p(np.maximum(album, 0.0))
            out[f"own_{tau}"] = np.log1p(song)
    own = np.minimum(np.bincount(r, np.exp(-age / 365.0), minlength=n), 3.0)
    total = float(own.sum()) or 1.0
    if lib["n_genres"]:
        got = np.bincount(lib["genre_code"], own[lib["genre_row"]], minlength=lib["n_genres"])
        share = lib["genre_size"] / n
        lift = np.clip(np.log((got + 5 * share + 1e-6) / ((total + 5) * share + 1e-6)), -3, 3)
        out["genre"] = np.bincount(lib["genre_row"], lift[lib["genre_code"]], minlength=n) / lib["genre_count"]
    else:
        out["genre"] = np.zeros(n)
    got = np.bincount(lib["era"], own, minlength=19)
    size = np.bincount(lib["era"], minlength=19)
    out["era"] = np.clip(np.log((got + 5) / (total * size / n + 5)), -3, 3)[lib["era"]]
    out["popularity"] = lib["popularity"]
    return {name: _z(out[name]) for name in FEATURES}


def _z(x):
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + np.float32(1e-6))


def _played_in(start: float, end: float, times, rows):
    import numpy as np

    return np.unique(rows[(times > start) & (times <= end)])


def _learn(windows: list[tuple[float, dict[str, Any]]], times, rows, n: int):
    """Weights per feature from (moment, features then) pairs; the answer is what was played in the days after."""
    import numpy as np

    X, y = [], []
    for j, (cut, feats) in enumerate(windows):
        hit = _played_in(cut, cut + STEP_DAYS * 86400, times, rows)
        if len(hit) < MIN_WINDOW_PLAYS:
            continue
        miss = np.setdiff1d(np.random.default_rng(j + 1).choice(n, min(NEGATIVES, n), replace=False), hit)
        idx = np.r_[hit, miss]
        X.append(np.stack([feats[f][idx] for f in FEATURES], axis=1))
        y.append(np.r_[np.ones(len(hit)), np.zeros(len(miss))])
    if len(X) < MIN_WINDOWS:
        return None
    return audio._logistic(np.concatenate(X).astype(float), np.concatenate(y), lam=RIDGE)


def _apply(w, feats: dict[str, Any]):
    import numpy as np

    return sum(feats[f] * np.float32(w[i]) for i, f in enumerate(FEATURES))


def check(score, cut: float, lib: dict[str, Any], times, rows) -> dict[str, float] | None:
    """How well `score`, made at `cut`, found what was played after it: AUC and the share within the TOP best, for all
    songs and for songs never heard before. Songs of the two weeks before are left out: playlists skip those too."""
    import numpy as np

    n, song = lib["n"], lib["song"]
    end = cut + STEP_DAYS * 86400
    before = np.unique(song[rows[times <= cut]])
    fresh = ~np.isin(song, np.unique(song[_played_in(cut - 14 * 86400, cut, times, rows)]))
    hit = _played_in(cut, end, times, rows)
    hit = hit[fresh[hit]]
    if len(hit) < MIN_WINDOW_PLAYS:
        return None
    heard = np.isin(song, before)
    top = min(TOP, max(1, n // 10))

    def recall(targets, allowed) -> float:
        s = np.where(allowed, score, -np.inf)
        inside = np.zeros(n, dtype=bool)
        inside[np.argpartition(-s, top - 1)[:top]] = True
        return float(inside[targets].mean())

    is_hit = np.zeros(n, dtype=bool)
    is_hit[hit] = True
    rest = np.flatnonzero(fresh & ~is_hit)
    miss = np.random.default_rng(3).choice(rest, min(8000, len(rest)), replace=False)
    labels = np.r_[np.ones(len(hit)), np.zeros(len(miss))]
    new = hit[~heard[hit]]
    return {"auc": audio._auc(np.r_[score[hit], score[miss]], labels), "recall": recall(hit, fresh),
            "recall_new": recall(new, fresh & ~heard) if len(new) >= 5 else float("nan")}


def _mean(results: list[dict[str, float]]) -> dict[str, float]:
    import numpy as np

    out = {}
    for k in ("auc", "recall", "recall_new"):
        values = [r[k] for r in results if r[k] == r[k]]
        out[k] = round(float(np.mean(values)), 3) if values else None
    return out


def _skips(since: int) -> list[tuple[float, str]]:
    """(time, track) of every skip: seen by Roon, inferred from a playlist, or a thumbs down."""
    from datetime import datetime

    def stamp(text: str | None) -> float:
        try:
            return datetime.fromisoformat((text or "").replace("Z", "+00:00")).timestamp()
        except ValueError:
            return float(since)

    out: list[tuple[float, str]] = []
    try:
        from backend import roon_plays

        out += [(float(ts), rk) for ts, rk, outcome, *_ in roon_plays.plays(since) if rk and outcome == "skipped"]
    except Exception as e:
        logger.debug("Roon skips unavailable: %s", e)
    conn = listening._conn()
    try:
        out += [(stamp(ps), rk) for rk, ps in conn.execute("SELECT rating_key, playlist_since FROM track_skips")]
        out += [(stamp(at), rk) for rk, at in conn.execute("SELECT rating_key, banned_at FROM track_bans")]
    finally:
        conn.close()
    return out


def _skip_penalty(now: float, lib: dict[str, Any], times, rows, skip_times, skip_rows):
    """Skips are rare (a handful a week), too few to learn a weight from: a fixed, modest penalty. Only the surplus
    counts, so an artist you play a lot is not marked down for one skip."""
    import numpy as np

    n = lib["n"]
    if not len(skip_rows):
        return np.zeros(n, dtype=np.float32)
    weigh = lambda t, r: np.bincount(r, np.exp(-np.maximum(now - t, 0) / 86400.0 / 120.0), minlength=n)  # noqa: E731
    skips, plays = weigh(skip_times, skip_rows), weigh(times, rows)

    def surplus(codes, size):
        s, p = np.bincount(codes, skips, minlength=size), np.bincount(codes, plays, minlength=size)
        return np.log1p(np.maximum(s - p, 0.0))[codes]

    return -(SKIP_TRACK * surplus(lib["song"], lib["n_songs"])
             + SKIP_ARTIST * surplus(lib["artist"], lib["n_artists"])).astype(np.float32)


def train(now: float | None = None, signature: Any = None) -> dict[str, Any] | None:
    """{"score": per sound-vector row, "info": check figures and weights}, or None when there is too little to learn
    from or it does not beat the sound-only model."""
    import numpy as np

    from backend import taste

    now = now or time.time()
    vecs = taste._vectors()
    keys, _, index, _ = audio._embeddings()
    if vecs is None or not keys:
        return None
    lib = _library(keys, signature)
    if lib is None:
        return None
    # One entry per listen: Roon also scrobbles to ListenBrainz, history() counts such a pair once
    heard = [(ts, index[rk]) for ts, rk, *_ in listening.history(0, int(now)) if rk in index]
    if len(heard) < 200:
        return None
    times = np.array([h[0] for h in heard], dtype=float)
    rows = np.array([h[1] for h in heard], dtype=np.int64)
    skip_list = [(ts, index[rk]) for ts, rk in _skips(int(now - 365 * 86400)) if rk in index]
    skip_times = np.array([s[0] for s in skip_list], dtype=float)
    skip_rows = np.array([s[1] for s in skip_list], dtype=np.int64)

    step = STEP_DAYS * 86400
    # windows[0] is the newest finished window: features two weeks ago, answer = what was played since
    windows = [(now - step * (j + 1), features(now - step * (j + 1), lib, vecs, times, rows, skip_times, skip_rows))
               for j in range(WINDOWS + TEST_WINDOWS)]
    ours, sound = [], []
    for j in range(TEST_WINDOWS):
        w = _learn(windows[j + 1:j + 1 + WINDOWS], times, rows, lib["n"])
        if w is None:
            continue
        cut, feats = windows[j]
        a, b = (check(s, cut, lib, times, rows) for s in (_apply(w, feats), feats["sound"]))
        if a and b:
            ours.append(a)
            sound.append(b)
    if not ours:
        return None
    result, before = _mean(ours), _mean(sound)
    info: dict[str, Any] = {"check": result, "check_sound_only": before, "windows": len(ours)}
    if result["auc"] < before["auc"] or result["recall"] <= before["recall"]:
        logger.info("Taste beyond sound does not win: %s against %s", result, before)
        return {"score": None, "info": info}
    w = _learn(windows[:WINDOWS], times, rows, lib["n"])
    if w is None:
        return None
    del windows
    score = _z(_apply(w, features(now, lib, vecs, times, rows, skip_times, skip_rows)))
    score = score + _skip_penalty(now, lib, times, rows, skip_times, skip_rows)
    info["weights"] = {f: round(float(w[i]), 2) for i, f in enumerate(FEATURES)}
    info["skips"] = len(skip_rows)
    return {"score": score.astype(np.float32), "info": info}
