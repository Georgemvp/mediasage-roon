"""Fork addition: a taste model that learns from what you listen to.

What it learns: which *sound* you play, out of everything in your library. A logistic model on the CLAP sound
vectors (the 128 standardised components of audio._reduced()), trained on the tracks you played (ListenBrainz
listens, Roon plays to the end, Plex play counts) against a random sample of the rest of your library; tracks you
skipped count as extra "no". It is retrained as listens come in, so it follows your taste as it grows and shifts.

How we know it gets better: every training first holds back your last 14 days, trains on what came before, and
checks how well it would have predicted those 14 days (AUC: 0.5 is guessing, 1.0 perfect). That figure is kept in
`taste_history`, so you can see it rise over the weeks (/api/health -> taste).

Measured on 2026-12-21 (3,400 listens since June): this model 0.76 (0.73 for tracks never played before) against
0.71 / 0.66 for the old bonus (the centroid of everything played to the end, which averages a varied taste into a
sound you rarely play). Artist and genre affinity made it worse (0.72 / 0.64), and would bring back the same
artists, so they are left out. A model per daypart was not better yet (too few listens per daypart); it is tried
at every training and takes part only for a daypart where it predicts better than the overall model.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from datetime import datetime
from typing import Any

from backend import audio, library_cache, listening

logger = logging.getLogger(__name__)

MIN_POSITIVES = 150         # tracks you played (with a sound vector) before the model is trusted
BACKGROUND = 6              # library tracks per played track as "not chosen" (at most 30,000)
SKIP_WEIGHT = 3             # a skipped track counts this many times as "no"
HOLDOUT_DAYS = 14           # the most recent listens the model has to predict at every training
MIN_AUC = 0.6               # below this the model is not used (no better than a hunch)
DAYPART_MIN = 300           # played tracks in a daypart before a daypart model is tried
DAYPART_GAIN = 0.01         # it must beat the overall model on the held-out days by at least this much
RETRAIN_S = 6 * 3600        # at most this often, and only when there are new listens
TOP = 5000                  # tracks that get a bonus (about 7% of the library)
BONUS = 0.5                 # for the track that sounds most like you; a mood match is 1 per mood


def _ensure(conn) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS taste_history (
                        trained_at REAL NOT NULL, positives INTEGER, auc REAL, auc_new REAL, dayparts TEXT)""")


def _conn():
    conn = library_cache.ensure_db_initialized()
    _ensure(conn)
    return conn


_lock = threading.Lock()
_model: dict[str, Any] = {}


def _examples(until: int | None = None) -> tuple[Counter, set[str], dict[str, Counter]]:
    """(played track -> times, skipped tracks, daypart -> played tracks) up to `until` (all when None)."""
    from backend import dayparts, roon_plays

    tz = listening._tz()
    played: Counter = Counter()
    by_part: dict[str, Counter] = {}
    for ts, rk, *_ in listening._listens(0, until):
        if rk:
            played[rk] += 1
            by_part.setdefault(dayparts.at(datetime.fromtimestamp(ts, tz))[1], Counter())[rk] += 1
    skipped: set[str] = set()
    try:
        for ts, rk, outcome, *_ in roon_plays.plays(0, until):
            if not rk:
                continue
            if outcome == "completed":
                played[rk] += 1
            elif outcome == "skipped":
                skipped.add(rk)
    except Exception as e:
        logger.warning("Roon plays not read for the taste model: %s", e)
    conn = listening._conn()
    try:
        skipped |= {r[0] for r in conn.execute("SELECT rating_key FROM track_skips")}
    finally:
        conn.close()
    # Plex play counts (Plexamp and the like, also from before ListenBrainz); for the check only those last played
    # before `until`
    for t in library_cache.get_tracks_by_filters(limit=0):
        if (t.get("view_count") or 0) > 0 and (until is None or (_when(t.get("last_viewed_at")) or until + 1) <= until):
            played[t["rating_key"]] += min(int(t["view_count"]), 3)
    for rk in list(skipped):
        if played.get(rk, 0) > 2:           # skipped once, but played plenty: still a yes
            skipped.discard(rk)
    return played, skipped, by_part


def _when(value) -> float | None:
    """A Plex time (epoch seconds or ISO text) as epoch seconds."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _fit(played_rows, skipped_rows, n: int, seed: int = 7):
    """Logistic model: played rows (1) against a background sample and the skipped rows (0)."""
    import numpy as np

    reduced = audio._reduced()
    rng = np.random.default_rng(seed)
    played_rows = np.asarray(sorted(set(played_rows)), dtype=int)
    taken = set(played_rows.tolist())
    count = min(30000, BACKGROUND * len(played_rows), n - len(taken))
    background = np.array([i for i in rng.choice(n, count, replace=False) if i not in taken], dtype=int)
    skipped_rows = np.array([r for r in skipped_rows if r not in taken], dtype=int)
    negatives = np.r_[background, np.repeat(skipped_rows, SKIP_WEIGHT)].astype(int)
    X = np.r_[reduced[played_rows], reduced[negatives]].astype(float)
    y = np.r_[np.ones(len(played_rows)), np.zeros(len(negatives))]
    return audio._logistic(X, y, lam=10.0, iterations=12)


def _scores(w):
    import numpy as np

    return audio._reduced() @ w[:-1].astype(np.float32) + np.float32(w[-1])


def _holdout_auc(score, test_rows, train_rows, n: int, seed: int = 5) -> float:
    import numpy as np

    rng = np.random.default_rng(seed)
    test_rows = np.asarray(sorted(set(test_rows)), dtype=int)
    exclude = set(train_rows) | set(test_rows.tolist())
    negatives = np.array([i for i in rng.choice(n, min(6000, n), replace=False) if i not in exclude], dtype=int)
    s = np.r_[score[test_rows], score[negatives]]
    y = np.r_[np.ones(len(test_rows)), np.zeros(len(negatives))]
    return audio._auc(s, y)


def train(now: float | None = None) -> dict[str, Any]:
    """Train the model on everything, after checking on the last HOLDOUT_DAYS how well it predicts. Returns info."""

    now = now or time.time()
    if audio._reduced() is None:
        return {"taste_model": "no sound vectors"}
    keys, _, index, _ = audio._embeddings()
    n = len(keys)
    cut = int(now - HOLDOUT_DAYS * 86400)
    rows = lambda ks: [index[k] for k in ks if k in index]  # noqa: E731

    # 1. Honest check: train on what came before the last 14 days, predict those 14 days
    before, skipped_before, parts_before = _examples(until=cut)
    after, _, parts_after = _examples_between(cut)
    auc = auc_new = float("nan")
    use_parts: dict[str, float] = {}
    tried_parts: dict[str, dict[str, float]] = {}
    train_rows = rows(before)
    if len(train_rows) >= MIN_POSITIVES and len(rows(after)) >= 10:
        w = _fit(train_rows, rows(skipped_before), n)
        overall = _scores(w)
        auc = _holdout_auc(overall, rows(after), train_rows, n)
        new_rows = rows(k for k in after if k not in before)
        if len(new_rows) >= 10:
            auc_new = _holdout_auc(overall, new_rows, train_rows, n)
        z = (overall - overall.mean()) / (overall.std() + 1e-9)
        for part, counter in parts_before.items():
            test = rows(parts_after.get(part, {}))
            if len(rows(counter)) < DAYPART_MIN or len(test) < 10:
                continue
            ps = _scores(_fit(rows(counter), rows(skipped_before), n))
            mixed = z + (ps - ps.mean()) / (ps.std() + 1e-9)
            a_all, a_mix = _holdout_auc(overall, test, train_rows, n), _holdout_auc(mixed, test, train_rows, n)
            tried_parts[part] = {"overall": round(a_all, 3), "with_daypart": round(a_mix, 3)}
            if a_mix >= a_all + DAYPART_GAIN:
                use_parts[part] = round(a_mix, 3)

    # 2. The model itself, on everything
    played, skipped, parts = _examples()
    played_rows = rows(played)
    info: dict[str, Any] = {"taste_positives": len(played_rows), "taste_auc": None if auc != auc else round(auc, 3),
                            "taste_auc_new": None if auc_new != auc_new else round(auc_new, 3),
                            "taste_dayparts": sorted(use_parts), "trained_at": now}
    if len(played_rows) < MIN_POSITIVES:
        info["taste_model"] = "too few listens"
        return {"info": info}
    if auc == auc and auc < MIN_AUC:
        info["taste_model"] = "too weak"
        return {"info": info}
    overall = _scores(_fit(played_rows, rows(skipped), n))
    part_scores = {p: _scores(_fit(rows(parts[p]), rows(skipped), n)) for p in use_parts if p in parts}
    info["taste_model"] = "clap-logistic"
    _record(info, tried_parts)
    return {"info": info, "overall": overall, "dayparts": part_scores, "listens": _listen_count()}


def _examples_between(since: int) -> tuple[Counter, set[str], dict[str, Counter]]:
    """Played tracks (and per daypart) after `since`: what the held-back model has to predict."""
    from backend import dayparts

    tz = listening._tz()
    played: Counter = Counter()
    by_part: dict[str, Counter] = {}
    for ts, rk, *_ in listening._listens(since):
        if rk:
            played[rk] += 1
            by_part.setdefault(dayparts.at(datetime.fromtimestamp(ts, tz))[1], Counter())[rk] += 1
    return played, set(), by_part


def _listen_count() -> int:
    conn = listening._conn()
    try:
        return int(conn.execute("SELECT COUNT(*) FROM listens").fetchone()[0])
    finally:
        conn.close()


def _record(info: dict[str, Any], tried: dict[str, Any]) -> None:
    """One row per day at most: enough to see the trend without a row per generation."""
    conn = _conn()
    try:
        last = conn.execute("SELECT MAX(trained_at) FROM taste_history").fetchone()[0]
        if last and info["trained_at"] - last < 20 * 3600:
            conn.execute("DELETE FROM taste_history WHERE trained_at = ?", (last,))
        conn.execute("INSERT INTO taste_history VALUES (?, ?, ?, ?, ?)",
                     (info["trained_at"], info["taste_positives"], info["taste_auc"], info["taste_auc_new"],
                      json.dumps({"used": info["taste_dayparts"], "tried": tried})))
        conn.commit()
    finally:
        conn.close()


def model(now: float | None = None) -> dict[str, Any]:
    """The current model: retrained when there are new listens and the last training is RETRAIN_S old."""
    now = now or time.time()
    with _lock:
        cached = _model.get("m")
        vectors_same = cached is not None and cached.get("vectors") is audio._emb_cache.get("reduced")
        fresh = cached is not None and now - cached["info"]["trained_at"] < RETRAIN_S
        if cached is not None and vectors_same and (fresh or cached.get("listens") == _listen_count()):
            return cached
        try:
            trained = train(now)
        except Exception as e:
            logger.warning("Taste model failed: %s", e)
            trained = {"info": {"taste_model": f"error: {e}"[:120], "trained_at": now}}
        trained["vectors"] = audio._emb_cache.get("reduced")
        _model["m"] = trained
        logger.info("Taste model: %s", trained["info"])
        return trained


def bonuses(daypart: str | None = None) -> tuple[dict[str, float], dict[str, Any]]:
    """Bonus for the TOP tracks that sound most like what you play (at this daypart when that is learned)."""
    import numpy as np

    m = model()
    info = dict(m["info"])
    info.pop("trained_at", None)
    score = m.get("overall")
    if score is None:
        return {}, info
    if daypart and daypart in (m.get("dayparts") or {}):
        part = m["dayparts"][daypart]
        score = (score - score.mean()) / (score.std() + 1e-9) + (part - part.mean()) / (part.std() + 1e-9)
        info["taste_daypart"] = daypart
    keys = audio._embeddings()[0]
    top = min(TOP, len(keys))
    best = np.argpartition(-score, top - 1)[:top]
    lo, hi = float(score[best].min()), float(score[best].max())
    span = max(hi - lo, 1e-6)
    return {keys[i]: BONUS * (0.25 + 0.75 * (float(score[i]) - lo) / span) for i in best}, info


def status() -> dict[str, Any]:
    """For /api/health: the latest training and how the check figure moved."""
    conn = _conn()
    try:
        rows = conn.execute("SELECT trained_at, positives, auc, auc_new, dayparts FROM taste_history "
                            "ORDER BY trained_at DESC LIMIT 60").fetchall()
    finally:
        conn.close()
    if not rows:
        return {"trained": False}
    t, positives, auc, auc_new, parts = rows[0]
    week_ago = next((r for r in rows if r[0] <= t - 6 * 86400), None)
    return {"trained": True, "trained_at": t, "positives": positives, "auc": auc, "auc_new": auc_new,
            "dayparts": (json.loads(parts) if parts else {}).get("used", []),
            "auc_week_ago": week_ago[2] if week_ago else None,
            "history": [{"at": r[0], "auc": r[2], "positives": r[1]} for r in reversed(rows[:30])]}
