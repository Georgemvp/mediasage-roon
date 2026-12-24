"""Fork addition: a taste model that learns from what you listen to.

Two steps. First the *sound* you play, out of everything in your library: a weighted logistic model (optionally
blended with multi-prototype similarity when that improves holdout AUC) on L2-normalized, un-whitened CLAP PCA
vectors (audio._pca_unit, falling back to audio._reduced), trained on ListenBrainz listens and Roon plays (more
plays weigh more, up to a point) against a background sample of the library; skipped tracks and explicit
thumbs-down bans count as TRUE negatives. Then backend/affinity.py adds artist, album, genre, era, popularity and
recency, with weights learned from your own past fortnights. Its score replaces the sound-only one as long as it
predicts better; ranks() gives every track's place in your taste (0-1) to the playlist generator.

Every training first holds back the last 14 days, filters skips to <= cut (no leakage), trains on what
came before, and checks AUC on the held-out 14 days (including Roon plays). Trained scores and metadata
are persisted in SQLite (`taste_model`) keyed by the audio vector signature so restarts are instant.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import Counter
from datetime import datetime
from typing import Any

from backend import audio, library_cache, listening

logger = logging.getLogger(__name__)

HISTORY_DAYS = 730          # sliding 2-year window
MIN_POSITIVES = 150         # tracks played (with a sound vector) before the model is trusted
BACKGROUND = 6              # library tracks per played track as "not chosen" (at most 30,000)
SKIP_WEIGHT = 3.0           # skipped track weight as negative
BAN_WEIGHT = 6.0            # explicit thumbs-down weight as negative
HOLDOUT_DAYS = 14           # most recent listens held out at every training
MIN_AUC = 0.6               # below this the model is not used
DAYPART_MIN = 300           # played tracks in a daypart before a daypart model is tried
DAYPART_GAIN = 0.01         # must beat the overall model on held-out days by at least this much
RETRAIN_S = 6 * 3600        # at most this often, and only when listens/skips/bans change
TOP = 5000                  # tracks that get a positive bonus (~7% of library)
BOTTOM = 3500               # tracks in strongly-disliked tail that get a mild negative penalty (~5%)
BONUS = 0.5                 # max positive bonus (mood match = 1.0)
PENALTY = -0.4              # max negative penalty for strongly disliked sound
PROTOTYPES = 8              # taste islands for multi-modal similarity blend

MODEL_VERSION = "learned-1"  # raise when the model works differently: a stored one of another version is not used

_ensured_dbs: set[str] = set()
_lock = threading.Lock()
_model: dict[str, Any] = {}


def _ensure(conn) -> None:
    key = str(library_cache.DB_PATH)
    if key in _ensured_dbs:
        return
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS taste_history (
            trained_at REAL NOT NULL, positives INTEGER, auc REAL, auc_new REAL, dayparts TEXT
        );
        CREATE TABLE IF NOT EXISTS taste_model (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            vector_sig TEXT,
            info TEXT,
            listens INTEGER,
            overall BLOB,
            dayparts TEXT
        );
    """)
    _ensured_dbs.add(key)


def _conn():
    conn = library_cache.ensure_db_initialized()
    _ensure(conn)
    return conn


def _vectors():
    """Prefer un-whitened L2-normalized PCA (_pca_unit) when real vectors exist; fall back to _reduced."""
    # Respect unit tests that monkeypatch audio._reduced directly
    if hasattr(audio, "_emb_cache") and "pca_unit" in audio._emb_cache:
        return audio._emb_cache["pca_unit"]
    if "reduced" in getattr(audio, "_emb_cache", {}) and not hasattr(audio, "_pca_basis"):
        return audio._reduced()
    # If audio._reduced was explicitly monkeypatched in a test (not the original function)
    if getattr(audio._reduced, "__name__", "") != "_reduced":
        return audio._reduced()
    unit = audio._pca_unit() if hasattr(audio, "_pca_unit") else None
    return unit if unit is not None else audio._reduced()


def _vector_sig() -> str:
    try:
        st = audio.status()
        return f"{st.get('synced_at')}|{st.get('embedded')}"
    except Exception:
        return "none"


def _examples(until: int | None = None) -> tuple[Counter, set[str], dict[str, Counter]]:
    """(played track -> count, skipped/banned tracks, daypart -> played tracks) up to `until`."""
    from backend import dayparts, roon_plays

    tz = listening._tz()
    ref = float(until or time.time())
    played: Counter = Counter()
    by_part: dict[str, Counter] = {}
    since = int(ref - HISTORY_DAYS * 86400)
    # Roon scrobbles to ListenBrainz: history() counts a play that both of them saw once
    for ts, rk, *_ in listening.history(since, until):
        if rk:
            played[rk] += 1
            by_part.setdefault(dayparts.at(datetime.fromtimestamp(ts, tz))[1], Counter())[rk] += 1

    skipped_counts: Counter = Counter()
    try:
        for ts, rk, outcome, *_ in roon_plays.plays(since, until):
            if rk and outcome == "skipped":
                skipped_counts[rk] += 1
    except Exception as e:
        logger.warning("Roon plays not read for the taste model: %s", e)

    conn = listening._conn()
    try:
        for (rk, ps) in conn.execute("SELECT rating_key, playlist_since FROM track_skips"):
            if until is not None and ps:
                try:
                    ps_ts = datetime.fromisoformat(ps.replace("Z", "+00:00")).timestamp()
                    if ps_ts > until:
                        continue
                except ValueError:
                    pass
            skipped_counts[rk] += 1
        banned_keys = {r[0] for r in conn.execute("SELECT rating_key FROM track_bans")}
    finally:
        conn.close()

    skipped: set[str] = set(banned_keys)
    for rk, s_cnt in skipped_counts.items():
        # A track skipped at least as often as half its plays stays negative (fixes the old "played once = never negative" bug)
        if played.get(rk, 0) <= 2 * s_cnt:
            skipped.add(rk)
    return played, skipped, by_part


def _examples_between(since: int) -> tuple[Counter, set[str], dict[str, Counter]]:
    """Played tracks (ListenBrainz + Roon) after `since`: held-out evaluation target."""
    from backend import dayparts

    tz = listening._tz()
    played: Counter = Counter()
    by_part: dict[str, Counter] = {}
    for ts, rk, *_ in listening.history(since):
        if rk:
            played[rk] += 1
            by_part.setdefault(dayparts.at(datetime.fromtimestamp(ts, tz))[1], Counter())[rk] += 1
    return played, set(), by_part


def _fit(played_rows, skipped_rows, n: int, seed: int = 7, play_weights=None):
    """Weighted logistic model: positives (minus explicitly skipped/banned rows!) vs background + negatives."""
    import numpy as np

    vecs = _vectors()
    rng = np.random.default_rng(seed)
    skipped_set = set(int(r) for r in skipped_rows)
    if isinstance(played_rows, dict):
        pos_items = sorted((int(r), float(w)) for r, w in played_rows.items() if int(r) not in skipped_set)
        pos_arr = np.asarray([r for r, _ in pos_items], dtype=int)
        pos_w = np.asarray([max(0.5, min(3.0, math.log1p(w))) for _, w in pos_items], dtype=float)
    else:
        pos_list = sorted(set(int(r) for r in played_rows) - skipped_set)
        pos_arr = np.asarray(pos_list, dtype=int)
        if play_weights is not None:
            pos_w = np.asarray([max(0.5, min(3.0, float(play_weights.get(r, 1.0)))) for r in pos_list], dtype=float)
        else:
            pos_w = np.ones(len(pos_arr), dtype=float)

    taken = set(pos_arr.tolist())
    count = min(30000, max(100, BACKGROUND * max(1, len(pos_arr))), max(0, n - len(taken)))
    bg = np.array([i for i in rng.choice(n, count, replace=False) if i not in taken], dtype=int) if count else np.zeros(0, dtype=int)
    skip_arr = np.asarray(sorted(skipped_set), dtype=int)

    neg_idx = np.r_[bg, skip_arr].astype(int)
    neg_w = np.r_[np.ones(len(bg), dtype=float), np.full(len(skip_arr), SKIP_WEIGHT, dtype=float)]
    X = np.r_[vecs[pos_arr], vecs[neg_idx]].astype(float)
    y = np.r_[np.ones(len(pos_arr)), np.zeros(len(neg_idx))]
    sw = np.r_[pos_w, neg_w]
    return audio._logistic(X, y, lam=10.0, iterations=12, sample_weight=sw)


def _scores(w):
    import numpy as np

    vecs = _vectors()
    return vecs @ w[:-1].astype(np.float32) + np.float32(w[-1])


def _prototype_scores(pos_rows):
    """Max cosine similarity to k taste islands (multi-modal taste representation)."""
    import numpy as np

    from backend import discovery

    vecs = _vectors()
    pos_arr = np.asarray(sorted(set(pos_rows)), dtype=int)
    if len(pos_arr) < max(30, PROTOTYPES * 4):
        return None
    sample = vecs[pos_arr].astype(np.float32)
    norms = np.maximum(np.linalg.norm(sample, axis=1, keepdims=True), np.float32(1e-9))
    sample = sample / norms
    _, centers = discovery.kmeans(sample, min(PROTOTYPES, max(2, len(sample) // 25)), iterations=10, seed=5, spherical=True)
    v_norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), np.float32(1e-9))
    sims = (vecs / v_norms) @ centers.T
    return sims.max(axis=1).astype(np.float32)


def _holdout_auc(score, test_rows, train_rows, n: int, seed: int = 5) -> float:
    import numpy as np

    rng = np.random.default_rng(seed)
    test_rows = np.asarray(sorted(set(test_rows)), dtype=int)
    exclude = set(train_rows) | set(test_rows.tolist())
    negatives = np.array([i for i in rng.choice(n, min(6000, n), replace=False) if i not in exclude], dtype=int)
    s = np.r_[score[test_rows], score[negatives]]
    y = np.r_[np.ones(len(test_rows)), np.zeros(len(negatives))]
    return audio._auc(s, y)


def _listen_count() -> int:
    conn = listening._conn()
    try:
        total = int(conn.execute("SELECT COUNT(*) FROM listens").fetchone()[0])
        for tbl in ("roon_plays", "track_skips", "track_bans"):
            try:
                total += int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            except Exception:
                pass
        return total
    finally:
        conn.close()


def _save_model(sig: str, trained: dict[str, Any]) -> None:
    if sig in ("", "none", "None|0") or "overall" not in trained or trained["overall"] is None:
        return
    try:
        import numpy as np

        conn = _conn()
        try:
            dp_blob = {k: v.astype("<f4").tobytes().hex() for k, v in (trained.get("dayparts") or {}).items()}
            conn.execute(
                "INSERT OR REPLACE INTO taste_model (id, vector_sig, info, listens, overall, dayparts) "
                "VALUES (1, ?, ?, ?, ?, ?)",
                (
                    f"{MODEL_VERSION}|{sig}",
                    json.dumps(trained["info"]),
                    int(trained.get("listens") or 0),
                    np.asarray(trained["overall"], dtype="<f4").tobytes(),
                    json.dumps(dp_blob),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        logger.debug("Taste model save skipped: %s", e)


def _load_model(sig: str, expected_len: int) -> dict[str, Any] | None:
    if sig in ("", "none", "None|0"):
        return None
    try:
        import numpy as np

        conn = _conn()
        try:
            row = conn.execute("SELECT vector_sig, info, listens, overall, dayparts FROM taste_model WHERE id = 1").fetchone()
        finally:
            conn.close()
        if not row or row[0] != f"{MODEL_VERSION}|{sig}" or not row[3]:
            return None
        overall = np.frombuffer(row[3], dtype="<f4").copy()
        if len(overall) != expected_len:
            return None
        dp_raw = json.loads(row[4]) if row[4] else {}
        dayparts = {k: np.frombuffer(bytes.fromhex(v), dtype="<f4").copy() for k, v in dp_raw.items()}
        return {"info": json.loads(row[1]), "listens": row[2], "overall": overall, "dayparts": dayparts, "vector_sig": sig}
    except Exception as e:
        logger.debug("Taste model load skipped: %s", e)
        return None


def _record(info: dict[str, Any], tried: dict[str, Any]) -> None:
    """One row per day at most: enough to see the trend without a row per generation."""
    conn = _conn()
    try:
        last = conn.execute("SELECT MAX(trained_at) FROM taste_history").fetchone()[0]
        if last and info["trained_at"] - last < 20 * 3600:
            conn.execute("DELETE FROM taste_history WHERE trained_at = ?", (last,))
        conn.execute(
            "INSERT INTO taste_history VALUES (?, ?, ?, ?, ?)",
            (info["trained_at"], info["taste_positives"], info["taste_auc"], info["taste_auc_new"],
             json.dumps({"used": info["taste_dayparts"], "tried": tried, "check": info.get("taste_check"),
                         "sound_only": info.get("taste_check_sound_only"), "weights": info.get("taste_weights")})),
        )
        conn.commit()
    finally:
        conn.close()


def train(now: float | None = None) -> dict[str, Any]:
    """Train the model on everything, after validating on the last HOLDOUT_DAYS."""
    import numpy as np

    now = now or time.time()
    vecs = _vectors()
    if vecs is None:
        return {"taste_model": "no sound vectors"}
    keys, _, index, _ = audio._embeddings()
    n = len(keys)
    cut = int(now - HOLDOUT_DAYS * 86400)
    rows = lambda ks: [index[k] for k in ks if k in index]  # noqa: E731

    # 1. Honest check on last 14 days
    before, skipped_before, parts_before = _examples(until=cut)
    after, _, parts_after = _examples_between(cut)
    auc = auc_new = float("nan")
    proto_weight = 0.0
    use_parts: dict[str, float] = {}
    tried_parts: dict[str, dict[str, float]] = {}
    train_rows = rows(before)
    if len(train_rows) >= MIN_POSITIVES and len(rows(after)) >= 10:
        skip_rows_before = rows(skipped_before)
        play_w_before = {index[k]: max(0.5, min(3.0, math.log1p(c))) for k, c in before.items() if k in index}
        w = _fit(train_rows, skip_rows_before, n, play_weights=play_w_before)
        overall = _scores(w)
        auc = _holdout_auc(overall, rows(after), train_rows, n)
        # Try blending multi-prototype similarity (only kept if it beats pure logistic on holdout!)
        proto = _prototype_scores([r for r in train_rows if r not in set(skip_rows_before)])
        if proto is not None:
            z_log = (overall - overall.mean()) / (overall.std() + 1e-9)
            z_pro = (proto - proto.mean()) / (proto.std() + 1e-9)
            blended = 0.75 * z_log + 0.25 * z_pro
            auc_blend = _holdout_auc(blended, rows(after), train_rows, n)
            if auc_blend >= auc + 0.003:
                proto_weight = 0.25
                auc = auc_blend
                overall = blended
        new_rows = rows(k for k in after if k not in before)
        if len(new_rows) >= 10:
            auc_new = _holdout_auc(overall, new_rows, train_rows, n)
        z = (overall - overall.mean()) / (overall.std() + 1e-9)
        for part, counter in parts_before.items():
            test = rows(parts_after.get(part, {}))
            if len(rows(counter)) < DAYPART_MIN or len(test) < 10:
                continue
            ps = _scores(_fit(rows(counter), skip_rows_before, n))
            mixed = z + (ps - ps.mean()) / (ps.std() + 1e-9)
            a_all, a_mix = _holdout_auc(overall, test, train_rows, n), _holdout_auc(mixed, test, train_rows, n)
            tried_parts[part] = {"overall": round(a_all, 3), "with_daypart": round(a_mix, 3)}
            if a_mix >= a_all + DAYPART_GAIN:
                use_parts[part] = round(a_mix, 3)

    # 2. Final model on everything
    played, skipped, parts = _examples()
    played_rows = rows(played)
    info: dict[str, Any] = {
        "taste_positives": len(played_rows),
        "taste_auc": None if auc != auc else round(auc, 3),
        "taste_auc_new": None if auc_new != auc_new else round(auc_new, 3),
        "taste_dayparts": sorted(use_parts),
        "taste_proto_weight": proto_weight,
        "trained_at": now,
    }
    if len(played_rows) < MIN_POSITIVES:
        info["taste_model"] = "too few listens"
        return {"info": info}
    # 3. Taste beyond sound (artist, album, genre, era...), used only when it predicted the past weeks better
    try:
        from backend import affinity

        wider = affinity.train(now, signature=_vector_sig())
    except Exception as e:
        logger.warning("Taste beyond sound failed: %s", e)
        wider = None
    if wider is not None:
        info["taste_check"] = wider["info"]["check"]
        info["taste_check_sound_only"] = wider["info"]["check_sound_only"]
        if wider["score"] is not None:
            info.update(taste_model="learned", taste_weights=wider["info"]["weights"], taste_dayparts=[])
            _record(info, tried_parts)
            return {"info": info, "overall": wider["score"], "dayparts": {}, "listens": _listen_count()}
    if auc == auc and auc < MIN_AUC:
        info["taste_model"] = "too weak"
        return {"info": info}
    skip_rows = rows(skipped)
    play_w = {index[k]: max(0.5, min(3.0, math.log1p(c))) for k, c in played.items() if k in index}
    overall = _scores(_fit(played_rows, skip_rows, n, play_weights=play_w))
    if proto_weight > 0:
        proto = _prototype_scores([r for r in played_rows if r not in set(skip_rows)])
        if proto is not None:
            z_log = (overall - overall.mean()) / (overall.std() + 1e-9)
            z_pro = (proto - proto.mean()) / (proto.std() + 1e-9)
            overall = (1.0 - proto_weight) * z_log + proto_weight * z_pro
    part_scores = {p: _scores(_fit(rows(parts[p]), skip_rows, n)) for p in use_parts if p in parts}
    info["taste_model"] = "clap-logistic" if proto_weight == 0 else "clap-logistic+proto"
    _record(info, tried_parts)
    return {"info": info, "overall": np.asarray(overall, dtype=np.float32), "dayparts": part_scores, "listens": _listen_count()}


def model(now: float | None = None) -> dict[str, Any]:
    """The current model: loaded from SQLite on boot, retrained when listens change and RETRAIN_S elapsed."""
    now = now or time.time()
    with _lock:
        sig = _vector_sig()
        cached = _model.get("m")
        if cached is None:
            keys = audio._embeddings()[0]
            if keys:
                disk = _load_model(sig, len(keys))
                if disk is not None:
                    cached = disk
                    _model["m"] = disk
        sig_same = cached is not None and cached.get("vector_sig") == sig
        fresh = cached is not None and now - cached["info"]["trained_at"] < RETRAIN_S
        if cached is not None and sig_same and (fresh or cached.get("listens") == _listen_count()):
            return cached
        try:
            trained = train(now)
        except Exception as e:
            logger.warning("Taste model failed: %s", e)
            trained = {"info": {"taste_model": f"error: {e}"[:120], "trained_at": now}}
        trained["vector_sig"] = sig
        _model["m"] = trained
        _save_model(sig, trained)
        logger.info("Taste model: %s", trained["info"])
        return trained


def ranks() -> tuple[dict[str, float], dict[str, Any]]:
    """Every track's place in your taste: 0 (furthest from it) to 1 (closest). Empty without a usable model."""
    import numpy as np

    m = model()
    info = {k: v for k, v in m["info"].items() if k != "trained_at"}
    score = m.get("overall")
    if score is None:
        return {}, info
    if m.get("ranks") is None:
        keys = audio._embeddings()[0]
        place = np.empty(len(score), dtype=np.float32)
        place[np.argsort(score, kind="stable")] = np.linspace(0.0, 1.0, len(score), dtype=np.float32)
        m["ranks"] = dict(zip(keys, place.tolist()))
    return m["ranks"], info


def bonuses(daypart: str | None = None, include_penalties: bool = False) -> tuple[dict[str, float], dict[str, Any]]:
    """Bonus for the TOP tracks closest to taste (and optionally negative penalties for bottom tail)."""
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
    out = {keys[i]: BONUS * (0.25 + 0.75 * (float(score[i]) - lo) / span) for i in best}
    if include_penalties and len(keys) > top + 200:
        bot = min(BOTTOM, len(keys) - top)
        worst = np.argpartition(score, bot - 1)[:bot]
        w_lo, w_hi = float(score[worst].min()), float(score[worst].max())
        w_span = max(w_hi - w_lo, 1e-6)
        for i in worst:
            if keys[i] not in out:
                out[keys[i]] = PENALTY * (0.25 + 0.75 * (w_hi - float(score[i])) / w_span)
    return out, info


def status() -> dict[str, Any]:
    """For /api/health: the latest training and how the check figure moved."""
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT trained_at, positives, auc, auc_new, dayparts FROM taste_history ORDER BY trained_at DESC LIMIT 60"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return {"trained": False}
    t, positives, auc, auc_new, parts = rows[0]
    week_ago = next((r for r in rows if r[0] <= t - 6 * 86400), None)
    extra = json.loads(parts) if parts else {}
    return {
        "trained": True, "trained_at": t, "positives": positives, "auc": auc, "auc_new": auc_new,
        "dayparts": extra.get("used", []),
        "check": extra.get("check"), "check_sound_only": extra.get("sound_only"), "weights": extra.get("weights"),
        "auc_week_ago": week_ago[2] if week_ago else None,
        "history": [{"at": r[0], "auc": r[2], "positives": r[1],
                     "recall": ((json.loads(r[4]) if r[4] else {}).get("check") or {}).get("recall")}
                    for r in reversed(rows[:30])],
    }
