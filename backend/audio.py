"""Fork addition: audio analysis per track (tempo, key, energy, CLAP sound vector).

Plex' sonic analysis gives moods for a fraction of a library and neighbours capped at ~950 per track,
but no tempo, key or energy. A separate audio analyzer (RoonSage Analyzer) measures those per file.
tools/export_analyzer_features.py turns its database into a slim SQLite file; this module matches that
file to the library cache by artist + title and uses it to:

- describe a candidate to the AI ("96 bpm, low energy, bright");
- extend mood matching to untagged tracks: the CLAP vectors of the tracks that carry the wanted moods
  form a centroid, and every analysed track close to it scores as well;
- add the analyzer's descriptive tags (Dreamy, Driving, Golden Hour...) to the mood vocabulary;
- make transitions smooth: CLAP distance between neighbours, no tempo jumps, harmonically compatible
  keys (Camelot wheel);
- shape a playlist's energy over time (an "arc": build up, wind down, peak, stay high).

Accuracy (measured on this library, see tools/verify_analysis.py and README):
- tempo: the analyzer agreed with Deezer on 68% of tracks, with half/double-time errors on ~12%. Tempo is now
  reconciled from up to three sources (analyzer, Essentia, Deezer): two that agree win; one alone only counts
  when it is confident (reconcile_bpm).
- key: the analyzer's plain Krumhansl chroma often confuses major and minor and has no confidence; Essentia's
  KeyExtractor (with key strength) leads, and a key only counts for transitions when it is sure (reconcile_key).
- energy: the analyzer's "energy" is the RMS level, i.e. the mastering loudness (r = 0.98 with LUFS), and its
  CLAP "arousal" ranked classical above dance. Energy is now a model trained here on the CLAP vectors with Plex
  moods as labels (Energetic, Aggressive... vs Calm, Soothing...), checked by cross-validation; tracks without a
  vector get it from Essentia's loudness-independent cues (compute_energy). Values are percentiles (0..1).

Optional: without the file (AUDIO_FEATURES_DB, default data/analyzer-features.db) nothing changes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from backend import library_cache

logger = logging.getLogger(__name__)

SQL_CHUNK = 900
BPM_CONFIDENT = 0.5          # reconciled confidence: 0.85+ two sources agree, 0.6 one sure source, 0.25 a guess
KEY_CONFIDENT = 0.5
MOOD_TAG_MIN = 0.6           # analyzer mood score (0-1) from which it counts as a tag
CENTROID_TOP = 2500          # tracks that get a similarity bonus
CENTROID_BONUS = 2.0         # bonus for the most similar track (a mood match scores 1 per mood)
ANALYZER_MOODS = {"relaxed": "Relaxed", "happy": "Happy", "sad": "Sad", "danceable": "Danceable",
                  "party": "Party", "aggressive": "Aggressive"}

_lock = threading.Lock()
_emb_lock = threading.Lock()
_emb_cache: dict[str, Any] = {}
_ensured_dbs: set[str] = set()


def source_path() -> Path:
    return Path(os.environ.get("AUDIO_FEATURES_DB") or (library_cache.DATA_DIR / "analyzer-features.db"))


def check_path() -> Path:
    """Essentia's second opinion per Plex track (tools/verify_analysis.py publishes this snapshot)."""
    return Path(os.environ.get("AUDIO_CHECK_DB") or (library_cache.DATA_DIR / "analysis-check.snapshot.db"))


# =============================================================================
# Schema
# =============================================================================


_FEATURE_COLUMNS = ("rating_key", "bpm", "bpm_conf", "camelot", "energy", "valence", "dance", "acoustic",
                    "instrumental", "loudness", "popularity", "embedding", "key_conf", "bpm_source", "key_source",
                    "energy_source", "mbid")


def _ensure(conn) -> None:
    have = [row[1] for row in conn.execute("PRAGMA table_info(audio_features)")]
    if have and "key_conf" not in have:
        conn.execute("DROP TABLE audio_features")  # a cache: the next import fills it again
        conn.execute("DROP TABLE IF EXISTS audio_sync")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS audio_features (
            rating_key TEXT PRIMARY KEY,
            bpm REAL, bpm_conf REAL, camelot TEXT,
            energy REAL, valence REAL, dance REAL, acoustic REAL, instrumental REAL,
            loudness REAL, popularity INTEGER,
            embedding BLOB,
            key_conf REAL, bpm_source TEXT, key_source TEXT, energy_source TEXT, mbid TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_audio_features_mbid ON audio_features(mbid);
        CREATE TABLE IF NOT EXISTS audio_tags (
            rating_key TEXT NOT NULL,
            tag TEXT NOT NULL,
            PRIMARY KEY (rating_key, tag)
        );
        CREATE INDEX IF NOT EXISTS idx_audio_tags_tag ON audio_tags(tag);
        CREATE TABLE IF NOT EXISTS audio_sync (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            synced_at TEXT, source_mtime REAL, library_tracks INTEGER, matched INTEGER, embedded INTEGER
        );
    """)
    if "quality" not in {row[1] for row in conn.execute("PRAGMA table_info(audio_sync)")}:
        conn.execute("ALTER TABLE audio_sync ADD COLUMN quality TEXT")
        conn.execute("ALTER TABLE audio_sync ADD COLUMN check_mtime REAL")
    if "emb_hash" not in {row[1] for row in conn.execute("PRAGMA table_info(audio_features)")}:
        conn.execute("ALTER TABLE audio_features ADD COLUMN emb_hash TEXT")


_SCALAR_COLUMNS = tuple(c for c in _FEATURE_COLUMNS if c not in ("rating_key", "embedding"))


def _emb_hash(emb: bytes | None) -> str | None:
    return hashlib.blake2b(emb, digest_size=12).hexdigest() if emb else None


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-6
    return a == b


def _write_features(conn, rows: dict[str, dict[str, Any]], tags: list[tuple[str, str]]) -> dict[str, int]:
    """Store only what changed. A full rewrite moves ~120 MB of sound vectors through the shared folder on every
    import; with Essentia publishing a new measurement every few hours that stalled the whole container."""
    cols = ",".join(_SCALAR_COLUMNS)
    old = {r[0]: tuple(r)[1:] for r in conn.execute(f"SELECT rating_key, {cols}, emb_hash FROM audio_features")}
    stored = {r[0] for r in conn.execute("SELECT rating_key FROM audio_features WHERE embedding IS NOT NULL")}
    inserts, scalar_updates, emb_updates, hash_backfill = [], [], [], []
    for rk, r in rows.items():
        h = _emb_hash(r["embedding"])
        scalars = tuple(r[c] for c in _SCALAR_COLUMNS)
        prev = old.get(rk)
        if prev is None:
            inserts.append(tuple(r[c] for c in _FEATURE_COLUMNS) + (h,))
        elif h is not None and rk not in stored:
            # A hash without its vector: the backfill below used to note the hash of a vector it never stored
            emb_updates.append(scalars + (r["embedding"], h, rk))
        elif prev[-1] is None and h is not None:
            # rows from before emb_hash existed: the vector came from the same analyzer file, so only note its hash
            hash_backfill.append(scalars + (h, rk))
        elif prev[-1] != h:
            emb_updates.append(scalars + (r["embedding"], h, rk))
        elif not all(_same(a, b) for a, b in zip(prev[:-1], scalars)):
            scalar_updates.append(scalars + (rk,))
    gone = [(rk,) for rk in old if rk not in rows]
    vectors_changed = (sum(1 for r in inserts if r[-1]) + len(emb_updates)
                       + sum(1 for (rk,) in gone if old[rk][-1]))
    sets = ",".join(f"{c}=?" for c in _SCALAR_COLUMNS)
    marks = ",".join("?" * (len(_FEATURE_COLUMNS) + 1))
    conn.executemany(f"INSERT OR REPLACE INTO audio_features ({','.join(_FEATURE_COLUMNS)}, emb_hash) "
                     f"VALUES ({marks})", inserts)
    conn.executemany(f"UPDATE audio_features SET {sets}, embedding=?, emb_hash=? WHERE rating_key=?", emb_updates)
    conn.executemany(f"UPDATE audio_features SET {sets} WHERE rating_key=?", scalar_updates)
    conn.executemany(f"UPDATE audio_features SET {sets}, emb_hash=? WHERE rating_key=?", hash_backfill)
    conn.executemany("DELETE FROM audio_features WHERE rating_key=?", gone)
    old_tags = {(r[0], r[1]) for r in conn.execute("SELECT rating_key, tag FROM audio_tags")}
    new_tags = set(tags)
    conn.executemany("DELETE FROM audio_tags WHERE rating_key=? AND tag=?", old_tags - new_tags)
    conn.executemany("INSERT OR IGNORE INTO audio_tags VALUES (?, ?)", new_tags - old_tags)
    return {"inserted": len(inserts), "updated": len(scalar_updates) + len(hash_backfill), "vectors_rewritten": len(emb_updates),
            "removed": len(gone), "tags_changed": len(old_tags ^ new_tags), "vectors_changed": vectors_changed}


def _conn():
    conn = library_cache.ensure_db_initialized()
    _ensure(conn)
    return conn


# =============================================================================
# Matching the analyzer file to the library
# =============================================================================

_BRACKETS = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")
_SPLIT_ARTIST = re.compile(r"\s+(?:feat\.?|ft\.?|featuring|&|and|x|with)\s+|,|;|/", re.I)


def _alnum(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def norm_title(title: str) -> str:
    t = _BRACKETS.sub("", title or "")
    t = re.split(r"\s+-\s+", t)[0]
    return _alnum(t) or _alnum(title or "")


def norm_artist(artist: str) -> str:
    return _alnum(artist or "")


def primary_artist(artist: str) -> str:
    return _alnum(_SPLIT_ARTIST.split(artist or "")[0])


def _best(cands: list[tuple], album: str, duration_s: float | None) -> tuple:
    alb = _alnum(album or "")

    def cost(c: tuple) -> float:
        score = 0.0 if alb and _alnum(c[0] or "") == alb else 1.0
        if duration_s and c[1]:
            score += min(1.0, abs(c[1] - duration_s) / 30)
        return score

    return min(cands, key=cost)


SAME_LENGTH_S = 2.0        # two files of one recording differ less than this
VECTOR_LENGTH_S = 4.0      # a vector may come from another copy of the same song this close in length
LONG_TITLE = 20            # letters and digits: a title this long is not shared by accident


def _with_vector(best: tuple, cands: list[tuple], duration_s: float | None) -> bytes | None:
    """The sound vector of the best match, or of another copy of the same recording when that row has none (rows of
    files that were moved keep an older, unusable vector, and won on their album name)."""
    if best[14] is not None:
        return best[14]
    length = duration_s or best[1]
    close = [c for c in cands if c[14] is not None and length and c[1] and abs(c[1] - length) <= VECTOR_LENGTH_S]
    return min(close, key=lambda c: abs(c[1] - length))[14] if close else None


def _by_title(cands: list[tuple], title: str, album: str, duration_s: float | None) -> list[tuple]:
    """Same title, artist written differently: Plex names the album artist ("London Philharmonic Orchestra"), the
    file the composer or soloist. Only the same length counts, on the same album or with a telling title."""
    if not duration_s:
        return []
    alb = _alnum(album or "")
    return [c for c in cands if c[1] and abs(c[1] - duration_s) <= SAME_LENGTH_S
            and (len(title) >= LONG_TITLE or (alb and _alnum(c[0] or "") == alb))]


# =============================================================================
# Reconciling tempo and key from several measurements
# =============================================================================

ESS_RHYTHM_GOOD = 1.5        # Essentia RhythmExtractor2013 confidence: <1 very low, 1.5-3.5 good, >3.5 excellent
ESS_RHYTHM_EXCELLENT = 3.5
ANALYZER_BPM_SURE = 0.5


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def _same_tempo(a: float | None, b: float | None, tol: float = 0.04) -> bool:
    return bool(a and b and abs(_ratio(a, b) - 1) <= tol)


def _octave_apart(a: float | None, b: float | None) -> bool:
    return bool(a and b and any(abs(_ratio(a * f, b) - 1) <= 0.04 for f in (2.0, 0.5, 1.5, 2 / 3)))


def reconcile_bpm(analyzer: float | None, analyzer_conf: float | None, deezer: float | None,
                  essentia: float | None, essentia_conf: float | None) -> tuple[float | None, float, str]:
    """One tempo from up to three measurements: (bpm, confidence 0-1, source).

    Two that agree win (0.85; all three 0.95). Otherwise one confident measurement (0.6), where an octave
    disagreement is settled by the most plausible felt tempo (70-160 bpm). Otherwise a guess (0.25)."""
    srcs = {k: v for k, v in (("analyzer", analyzer), ("essentia", essentia), ("deezer", deezer)) if v and v > 0}
    if not srcs:
        return None, 0.0, ""
    names = list(srcs)
    agree = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if _same_tempo(srcs[a], srcs[b])]
    if agree:
        group = sorted({n for pair in agree for n in pair})
        value = sum(srcs[n] for n in group) / len(group)
        return round(value, 1), 0.95 if len(group) == 3 else 0.85, "+".join(group)
    sure = []
    if essentia and (essentia_conf or 0) >= ESS_RHYTHM_GOOD:
        sure.append(("essentia", essentia, 2 if (essentia_conf or 0) >= ESS_RHYTHM_EXCELLENT else 1))
    if analyzer and (analyzer_conf or 0) >= ANALYZER_BPM_SURE:
        sure.append(("analyzer", analyzer, 1))
    if sure:
        if len(sure) == 2 and _octave_apart(sure[0][1], sure[1][1]):
            plausible = [x for x in sure if 70 <= x[1] <= 160]
            if len(plausible) == 1:
                return round(plausible[0][1], 1), 0.6, plausible[0][0]
        name, value, _ = max(sure, key=lambda x: x[2])
        return round(value, 1), 0.6, name
    name = "essentia" if essentia else "analyzer" if analyzer else "deezer"
    return round(srcs[name], 1), 0.25, name


ANALYZER_KEY_MODEL = "hpcp-learned-v1"   # RoonSage's learned key estimator (analyzer >= 1.1.235)


def reconcile_key(analyzer: str | None, essentia: str | None, strength: float | None,
                  analyzer_conf: float | None = None,
                  analyzer_model: str | None = None) -> tuple[str | None, float, str]:
    """One key (Camelot) with a confidence: (camelot, confidence 0-1, source).

    Essentia's key strength leads; agreement with the analyzer raises it. The old analyzer alone is a guess (0.3):
    it agreed with Essentia on ~3 in 10 tracks. The learned estimator reports its own confidence, the chance it
    agrees with Essentia (held out: 83% at >= 0.7, 93% at >= 0.9); above 0.7 it counts as sure on its own."""
    if essentia:
        s = strength or 0
        conf = 0.8 if s >= 0.8 else 0.6 if s >= 0.65 else 0.35
        if analyzer == essentia:
            return essentia, max(conf, 0.85) if s >= 0.5 else 0.6, "essentia+analyzer"
        return essentia, conf, "essentia"
    if analyzer and analyzer_model == ANALYZER_KEY_MODEL and analyzer_conf is not None:
        conf = 0.7 if analyzer_conf >= 0.9 else 0.6 if analyzer_conf >= 0.7 else 0.35
        return analyzer, conf, "analyzer-hpcp"
    if analyzer:
        return analyzer, 0.3, "analyzer"
    return None, 0.0, ""


# =============================================================================
# Energy: a model, not the loudness
# =============================================================================

ENERGY_HIGH = {
    "Energetic", "Aggressive", "Intense", "Fiery", "Rowdy", "Raucous", "Boisterous", "Rollicking", "Exuberant",
    "Exciting", "Explosive", "Pulsing", "Urgent", "Visceral", "Volatile", "Rambunctious", "Driving", "Manic",
    "Thrilling", "Euphoric", "Brash", "Hostile", "Fierce", "Angry", "Belligerent", "Kinetic", "Hyper",
    "Bombastic", "Lively",
}
ENERGY_LOW = {
    "Calm/Peaceful", "Soothing", "Gentle", "Soft/Quiet", "Relaxed", "Laid-Back/Mellow", "Delicate", "Meditative",
    "Ethereal", "Dreamy", "Restrained", "Reserved", "Sparse", "Lazy", "Languid", "Tender", "Intimate", "Weary",
    "Somber",
}
CUE_NAMES = ("dance", "onset_rate", "dyn_complexity", "centroid", "flux")


def _logistic(X, y, lam: float = 10.0, iterations: int = 12, sample_weight=None):
    """L2-regularised logistic regression by Newton steps; X already standardised, bias added here."""
    import numpy as np

    Z = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    reg = lam * np.r_[np.ones(Z.shape[1] - 1), 0.0]
    sw = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (sw * (p - y)) + reg * w
        H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + np.diag(reg)
        w -= np.linalg.solve(H, g)
    return w


def _score(X, w):
    import numpy as np

    return np.hstack([X, np.ones((len(X), 1))]) @ w


def _auc(scores, labels) -> float:
    import numpy as np

    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = float(labels.sum())
    n0 = len(labels) - n1
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def _cue_matrix(cues: list[tuple]):
    import numpy as np

    M = np.array(cues, dtype=float)
    M[:, 3] = np.log(np.maximum(M[:, 3], 1.0))  # spectral centroid: perceived brightness is logarithmic
    return M


def _build_std_matrix(embeddings: dict[str, bytes], keys: list[str]):
    """Build unit-normalized, standardized float32 matrix without b''.join() or float64 full-matrix spikes."""
    import numpy as np

    dim = len(embeddings[keys[0]]) // 4
    X = np.empty((len(keys), dim), dtype=np.float32)
    for i, k in enumerate(keys):
        X[i] = np.frombuffer(embeddings[k], dtype="<f4")
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), np.float32(1e-9))
    X /= norms
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + np.float32(1e-6)
    X -= mu
    X /= sd
    return X, mu.astype(float), sd.astype(float)


def compute_energy(embeddings: dict[str, bytes], cues: dict[str, tuple], arousal: dict[str, float],
                   labels: dict[str, int], folds: int = 5, head: dict | None = None,
                   precomputed: tuple | None = None,
                   ) -> tuple[dict[str, float], dict[str, str], dict]:
    """Energy per track (percentile 0..1), its source, and how well it was checked."""
    import numpy as np

    quality: dict[str, Any] = {}
    logit: dict[str, float] = {}
    source: dict[str, str] = {}
    keys = [k for k, e in embeddings.items() if e] if precomputed is None else precomputed[0]
    if keys:
        if precomputed is not None:
            keys, X, mu, sd = precomputed
        else:
            X, mu, sd = _build_std_matrix(embeddings, keys)
        index = {k: i for i, k in enumerate(keys)}
        lab = [k for k in keys if k in labels]
        if len(lab) >= 200 and 0 < sum(labels[k] for k in lab) < len(lab):
            A = X[[index[k] for k in lab]].astype(float)
            y = np.array([labels[k] for k in lab], dtype=float)
            fold = np.random.default_rng(7).integers(0, folds, len(lab))
            aucs, accs = [], []
            for f in range(folds):
                w = _logistic(A[fold != f], y[fold != f])
                sc = _score(A[fold == f], w)
                aucs.append(_auc(sc, y[fold == f]))
                accs.append(float(((sc > 0) == (y[fold == f] == 1)).mean()))
            quality.update(energy_model="clap+plex-moods", labelled=len(lab), energetic=int(y.sum()),
                           cv_auc=round(float(np.mean(aucs)), 3), cv_accuracy=round(float(np.mean(accs)), 3))
            w = _logistic(A, y)
            sc_all = X @ w[:-1].astype(np.float32) + np.float32(w[-1])
            for k, v in zip(keys, sc_all):
                logit[k] = float(v)
                source[k] = "clap"
            if head is not None:
                head.update(mean=mu, scale=sd, weights=w)

    def fit_to_logit(names: list[str], M) -> tuple[Any, float] | None:
        """Least squares from other measurements onto the CLAP score (where both exist): (coef, R² held out)."""
        both = [i for i, k in enumerate(names) if k in logit and source.get(k) == "clap"]
        if len(both) < 300:
            return None
        Mb = np.hstack([M[both], np.ones((len(both), 1))])
        t = np.array([logit[names[i]] for i in both])
        test = np.random.default_rng(3).random(len(both)) < 0.2
        coef = np.linalg.lstsq(Mb[~test], t[~test], rcond=None)[0]
        resid = t[test] - Mb[test] @ coef
        r2 = 1 - float(resid.var()) / max(float(t[test].var()), 1e-9)
        return np.linalg.lstsq(Mb, t, rcond=None)[0], round(r2, 3)

    cue_keys = [k for k, c in cues.items() if c and all(v is not None for v in c)]
    if cue_keys and logit:
        M = _cue_matrix([cues[k] for k in cue_keys])
        M = (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-9)
        fitted = fit_to_logit(cue_keys, M)
        if fitted:
            coef, r2 = fitted
            quality["cue_r2"] = r2
            pred = np.hstack([M, np.ones((len(M), 1))]) @ coef
            cue_lab = [(float(p), labels[k]) for k, p in zip(cue_keys, pred) if k in labels]
            if cue_lab:
                quality["cue_auc"] = round(_auc(np.array([p for p, _ in cue_lab]),
                                                np.array([lbl for _, lbl in cue_lab], dtype=float)), 3)
            for k, p in zip(cue_keys, pred):
                if k not in logit:
                    logit[k] = float(p)
                    source[k] = "essentia"
    ar_keys = [k for k, v in arousal.items() if v is not None]
    if ar_keys and logit:
        fitted = fit_to_logit(ar_keys, np.array([[arousal[k]] for k in ar_keys]))
        if fitted:
            coef, r2 = fitted
            quality["arousal_r2"] = r2
            for k in ar_keys:
                if k not in logit:
                    logit[k] = float(coef[0] * arousal[k] + coef[1])
                    source[k] = "arousal"
    if not logit:  # no model possible (tiny library, no moods): arousal as is
        for k in ar_keys:
            logit[k] = arousal[k]
            source[k] = "arousal"
    order = sorted(logit, key=logit.get)
    n = max(len(order) - 1, 1)
    energy = {k: round(i / n, 4) for i, k in enumerate(order)}
    if head is not None and "weights" in head:
        head["quantiles"] = [logit[order[round(q * n)]] for q in (i / 100 for i in range(101))]
    quality["sources"] = {s: sum(1 for v in source.values() if v == s) for s in ("clap", "essentia", "arousal")}
    return energy, source, quality


def _energy_labels(conn, high_set: set[str] = ENERGY_HIGH, low_set: set[str] = ENERGY_LOW) -> dict[str, int]:
    """Plex moods (not the analyzer's own tags: that would be circular) as energetic (1) or calm (0)."""
    moods: dict[str, set[str]] = {}
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'track_moods'").fetchone():
        return {}
    for rk, mood in conn.execute("SELECT rating_key, mood FROM track_moods"):
        moods.setdefault(rk, set()).add(mood)
    out = {}
    for rk, ms in moods.items():
        high, low = bool(ms & high_set), bool(ms & low_set)
        if high != low:
            out[rk] = 1 if high else 0
    return out


VALENCE_BRIGHT = {"Cheerful", "Happy", "Sunny", "Joyous", "Playful", "Upbeat", "Bright", "Fun", "Exuberant",
                  "Carefree", "Celebratory", "Summery"}
VALENCE_DARK = {"Sad", "Melancholy", "Gloomy", "Dark", "Brooding", "Bleak", "Somber", "Plaintive", "Poignant",
                "Tense/Anxious", "Ominous"}


def compute_valence(embeddings: dict[str, bytes], labels: dict[str, int], folds: int = 5, head: dict | None = None,
                    precomputed: tuple | None = None,
                    ) -> tuple[dict[str, float], dict[str, Any]]:
    """Bright (1) vs dark (0) per track with a vector, as a percentile, learned like energy from Plex moods."""
    import numpy as np

    keys = [k for k, e in embeddings.items() if e] if precomputed is None else precomputed[0]
    lab = [k for k in keys if k in labels]
    if len(lab) < 200 or not 0 < sum(labels[k] for k in lab) < len(lab):
        return {}, {}
    if precomputed is not None:
        keys, X, mu, sd = precomputed
    else:
        X, mu, sd = _build_std_matrix(embeddings, keys)
    index = {k: i for i, k in enumerate(keys)}
    A = X[[index[k] for k in lab]].astype(float)
    y = np.array([labels[k] for k in lab], dtype=float)
    fold = np.random.default_rng(7).integers(0, folds, len(lab))
    aucs = []
    for f in range(folds):
        w = _logistic(A[fold != f], y[fold != f])
        aucs.append(_auc(_score(A[fold == f], w), y[fold == f]))
    auc = float(np.mean(aucs))
    quality = {"valence_model": "clap+plex-moods", "valence_labelled": len(lab), "valence_cv_auc": round(auc, 3)}
    if auc < 0.75:
        quality["valence_model"] = "analyzer (model too weak)"
        return {}, quality
    w = _logistic(A, y)
    sc = X @ w[:-1].astype(np.float32) + np.float32(w[-1])
    if head is not None:
        n = max(len(sc) - 1, 1)
        ordered = np.sort(sc)
        head.update(mean=mu, scale=sd, weights=w,
                    quantiles=[float(ordered[round(i / 100 * n)]) for i in range(101)])
    ranks = np.empty(len(sc))
    ranks[np.argsort(sc)] = np.arange(len(sc))
    return {k: round(float(r) / max(len(sc) - 1, 1), 3) for k, r in zip(keys, ranks)}, quality


def _load_checks() -> tuple[dict[str, dict], float | None]:
    path = check_path()
    if not path.exists():
        return {}, None
    try:
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        rows = {r["rating_key"]: dict(r) for r in c.execute("SELECT * FROM checks WHERE error IS NULL")}
        c.close()
        return rows, path.stat().st_mtime
    except sqlite3.Error as e:
        logger.warning("Essentia check file unreadable: %s", e)
        return {}, None


def import_features(force: bool = False) -> dict[str, Any]:
    """Match the analyzer file to the cached library, reconcile it with Essentia's measurements, model the
    energy, and store the result. Never raises."""
    src = source_path()
    if not src.exists():
        return {"success": False, "error": f"No analyzer file at {src}"}
    if not _lock.acquire(blocking=False):
        return {"success": False, "error": "Import already running"}
    try:
        mtime = src.stat().st_mtime
        checks, check_mtime = _load_checks()
        conn = _conn()
        try:
            library = conn.execute("SELECT rating_key, artist, title, album, duration_ms FROM tracks").fetchall()
            state = conn.execute("SELECT * FROM audio_sync WHERE id = 1").fetchone()
            labels = _energy_labels(conn)
            valence_labels = _energy_labels(conn, VALENCE_BRIGHT, VALENCE_DARK)
        finally:
            conn.close()
        if (not force and state and state["source_mtime"] == mtime and state["check_mtime"] == check_mtime
                and state["library_tracks"] == len(library)):
            return {"success": True, "skipped": True, "matched": state["matched"]}

        s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        have = {row[1] for row in s.execute("PRAGMA table_info(features)")}
        try:
            emb_model = (s.execute("SELECT value FROM meta WHERE key = 'embedding_model'").fetchone() or [None])[0]
        except sqlite3.OperationalError:
            emb_model = None
        extra = ", ".join(c if c in have else f"NULL AS {c}" for c in ("arousal", "deezer_bpm", "mbid", "match_key",
                                                                         "key_conf", "key_model"))
        index: dict[tuple[str, str], list[tuple]] = {}
        titles: dict[str, list[tuple]] = {}
        for row in s.execute(f"""SELECT album, duration, bpm, bpm_conf, camelot, energy, valence, dance, acoustic,
                                        instrumental, loudness, popularity, tags, moods, embedding, artist, title,
                                        {extra}
                                 FROM features"""):
            t = norm_title(row[16])
            if t:
                titles.setdefault(t, []).append(row)
            for a in {norm_artist(row[15]), primary_artist(row[15])}:
                if a and t:
                    index.setdefault((a, t), []).append(row)
        s.close()

        rows: dict[str, dict[str, Any]] = {}
        overrides: dict[str, list] = {}
        tags: list[tuple[str, str]] = []
        embeddings: dict[str, bytes] = {}
        cues: dict[str, tuple] = {}
        arousal: dict[str, float] = {}
        by_title = 0
        for rk, artist, title, album, duration_ms in library:
            t = norm_title(title)
            cands = index.get((norm_artist(artist), t)) or index.get((primary_artist(artist), t))
            length = duration_ms / 1000 if duration_ms else None
            if not cands:
                cands = _by_title(titles.get(t, []), t, album, length)
                by_title += bool(cands)
            c = _best(cands, album, length) if cands else None
            vector = _with_vector(c, cands, length) if c else None
            k = checks.get(rk)
            if c is None and k is None:
                continue
            a_bpm, a_conf, a_key = (c[2], c[3], c[4]) if c else (None, None, None)
            bpm, bpm_conf, bpm_src = reconcile_bpm(a_bpm, a_conf, c[18] if c else None,
                                                   k["bpm"] if k else None, k["bpm_conf"] if k else None)
            key, key_conf, key_src = reconcile_key(a_key, k["camelot"] if k else None,
                                                   k["key_strength"] if k else None,
                                                   c[21] if c else None, c[22] if c else None)
            rows[rk] = {
                "rating_key": rk, "bpm": bpm, "bpm_conf": bpm_conf, "camelot": key, "energy": None,
                "valence": c[6] if c else None, "dance": c[7] if c else None, "acoustic": c[8] if c else None,
                "instrumental": c[9] if c else None, "loudness": c[10] if c else None,
                "popularity": c[11] if c else None, "embedding": vector, "key_conf": key_conf,
                "bpm_source": bpm_src, "key_source": key_src, "energy_source": None, "mbid": c[19] if c else None,
            }
            if c and c[20]:
                bpm_ok = bpm is not None and bpm_conf >= BPM_CONFIDENT and ("essentia" in bpm_src or "deezer" in bpm_src)
                key_ok = key is not None and key_conf >= KEY_CONFIDENT and key_src.startswith("essentia")
                if bpm_ok or key_ok:
                    overrides[c[20]] = [round(bpm, 2) if bpm_ok else None, round(bpm_conf, 2) if bpm_ok else None,
                                        key if key_ok else None, round(key_conf, 2) if key_ok else None]
            if vector:
                embeddings[rk] = vector
            if k:
                cues[rk] = tuple(k.get(n) for n in CUE_NAMES)
            if c and (c[17] if c[17] is not None else c[5]) is not None:
                arousal[rk] = c[17] if c[17] is not None else c[5]
            if c:
                for tag in json.loads(c[12]) if c[12] else []:
                    tags.append((rk, tag))
                for mood, value in (json.loads(c[13]) if c[13] else {}).items():
                    if mood in ANALYZER_MOODS and value is not None and value >= MOOD_TAG_MIN:
                        tags.append((rk, ANALYZER_MOODS[mood]))

        # Free huge matching dicts before building the CLAP feature matrix
        essentia_checked = len(checks)
        del index, titles, checks
        energy_head: dict = {}
        valence_head: dict = {}
        emb_keys = [k for k, e in embeddings.items() if e]
        precomputed = (emb_keys, *_build_std_matrix(embeddings, emb_keys)) if emb_keys else None
        energy, energy_src, quality = compute_energy(embeddings, cues, arousal, labels, head=energy_head,
                                                     precomputed=precomputed)
        valence, valence_quality = compute_valence(embeddings, valence_labels, head=valence_head,
                                                   precomputed=precomputed)
        del precomputed, cues, arousal, labels, valence_labels
        quality.update(valence_quality)
        for rk, v in valence.items():
            rows[rk]["valence"] = v
        for rk, r in rows.items():
            e = energy.get(rk)
            r["energy"], r["energy_source"] = (round(e, 3) if e is not None else None), energy_src.get(rk)
        quality["calibration"] = write_calibration(energy_head, valence_head, overrides, emb_model)
        quality.update(
            matched_by_title=by_title, essentia_checked=essentia_checked, analyzer_matched=sum(1 for r in rows.values() if r["valence"] is not None),
            bpm_sources=_count(r["bpm_source"] for r in rows.values()),
            bpm_confident=sum(1 for r in rows.values() if r["bpm_conf"] >= BPM_CONFIDENT),
            key_confident=sum(1 for r in rows.values() if r["key_conf"] >= KEY_CONFIDENT),
        )

        conn = _conn()
        try:
            written = _write_features(conn, rows, tags)
            embedded = len(embeddings)
            conn.execute(
                "INSERT OR REPLACE INTO audio_sync (id, synced_at, source_mtime, library_tracks, matched, embedded, "
                "quality, check_mtime) VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), mtime, len(library), len(rows), embedded,
                 json.dumps(quality), check_mtime),
            )
            conn.commit()
        finally:
            conn.close()
        if written["vectors_changed"]:
            with _emb_lock:
                _emb_cache.clear()  # only then: reloading the vectors and their reduction costs ~10 s and ~100 MB
        logger.info("Audio features: %d of %d library tracks (%d with a sound vector, %d checked by Essentia); "
                    "written %s; energy model %s", len(rows), len(library), embedded, essentia_checked, written, quality)
        return {"success": True, "matched": len(rows), "embedded": embedded, "library": len(library),
                "quality": quality}
    except Exception as e:
        logger.exception("Audio feature import failed")
        return {"success": False, "error": str(e)}
    finally:
        _lock.release()


def calibration_path() -> Path:
    return Path(os.environ.get("ANALYZER_CALIBRATION_PATH") or library_cache.DATA_DIR / "analyzer-calibration.json")


def _head_json(head: dict) -> dict | None:
    if "weights" not in head or "quantiles" not in head:
        return None
    w = [float(x) for x in head["weights"]]
    return {"mean": [round(float(x), 7) for x in head["mean"]], "scale": [round(float(x), 7) for x in head["scale"]],
            "weights": [round(x, 7) for x in w[:-1]], "bias": round(w[-1], 7),
            "quantiles": [round(float(x), 5) for x in head["quantiles"]]}


def write_calibration(energy_head: dict, valence_head: dict, overrides: dict[str, list],
                      embedding_model: str | None = None) -> dict[str, Any]:
    """The analyzer (RoonSage) applies this to its own rows, so its data is as accurate as MediaSage's:

    - energy / valence heads (only for vectors of `embedding_model`): unit-normalise the CLAP vector, standardise with mean/scale, dot weights + bias, then
      the percentile from 101 quantiles. The same numbers MediaSage gets, also for tracks analysed later.
    - tracks: analyzer match_key -> [bpm, bpm_conf, camelot, key_conf] where Essentia or Deezer confirmed a better
      value (null = keep the analyzer's own).
    Written only when the content changes; `version` is its hash. Never raises.
    """
    import hashlib

    try:
        body = {"format": 1, "embedding_dim": len(energy_head.get("mean", [])) or None,
                "embedding_model": embedding_model,  # the heads only fit vectors of this model
                "energy": _head_json(energy_head), "valence": _head_json(valence_head),
                "tracks": dict(sorted(overrides.items()))}
        text = json.dumps(body, separators=(",", ":"), sort_keys=True)
        version = hashlib.sha1(text.encode()).hexdigest()[:12]
        path = calibration_path()
        if path.exists():
            try:
                if json.loads(path.read_text()).get("version") == version:
                    return {"version": version, "changed": False, "tracks": len(overrides)}
            except ValueError:
                pass
        body.update(version=version, created_at=datetime.now(timezone.utc).isoformat())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, separators=(",", ":")))
        os.replace(tmp, path)
        return {"version": version, "changed": True, "tracks": len(overrides)}
    except Exception as e:
        logger.warning("Writing the analyzer calibration failed: %s", e)
        return {"error": str(e)[:200]}


def _count(values: Iterable[str | None]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v or "none"] = out.get(v or "none", 0) + 1
    return out


def import_if_due() -> None:
    """after_sync hook / startup. Never raises."""
    try:
        import_features()
    except Exception:
        logger.exception("Audio feature import step failed")
    warm()


def import_now() -> None:
    """POST /api/audio/import: a forced import, then warm the vectors again."""
    import_features(force=True)
    warm()


def warm() -> None:
    """Load the sound vectors and their reduction now, in the background, so the first playlist does not wait."""
    try:
        _reduced()
    except Exception:
        logger.exception("Warming the sound vectors failed")


def status() -> dict[str, Any]:
    try:
        conn = _conn()
        try:
            row = conn.execute("SELECT * FROM audio_sync WHERE id = 1").fetchone()
        finally:
            conn.close()
    except Exception:
        row = None
    return {
        "available": source_path().exists(),
        "matched": row["matched"] if row else 0,
        "embedded": row["embedded"] if row else 0,
        "library_tracks": row["library_tracks"] if row else 0,
        "synced_at": row["synced_at"] if row else None,
        "importing": _lock.locked(),
        "quality": json.loads(row["quality"]) if row and row["quality"] else None,
    }


# =============================================================================
# Reading features
# =============================================================================

_FIELDS = ("bpm", "bpm_conf", "camelot", "energy", "valence", "dance", "acoustic", "instrumental",
           "loudness", "popularity", "key_conf", "energy_source")


def features_for(keys: Iterable[str]) -> dict[str, dict[str, Any]]:
    keys = list(dict.fromkeys(keys))
    out: dict[str, dict[str, Any]] = {}
    if not keys:
        return out
    conn = _conn()
    try:
        for i in range(0, len(keys), SQL_CHUNK):
            chunk = keys[i : i + SQL_CHUNK]
            marks = ",".join("?" * len(chunk))
            for row in conn.execute(
                f"SELECT rating_key, {', '.join(_FIELDS)} FROM audio_features WHERE rating_key IN ({marks})", chunk
            ):
                out[row[0]] = {f: row[i + 1] for i, f in enumerate(_FIELDS)}
        return out
    finally:
        conn.close()


def _embeddings():
    """(keys, unit-length matrix, key -> row, median random-pair distance), cached until the next import."""
    with _emb_lock:
        if "matrix" in _emb_cache:
            return _emb_cache["keys"], _emb_cache["matrix"], _emb_cache["index"], _emb_cache["median"]
        import numpy as np

        conn = _conn()
        keys: list[str] = []
        matrix = None
        try:
            total = conn.execute("SELECT COUNT(*) FROM audio_features WHERE embedding IS NOT NULL").fetchone()[0]
            if not total:
                matrix = np.zeros((0, 512), dtype=np.float32)
                median = 1.0
            else:
                cur = conn.execute("SELECT rating_key, embedding FROM audio_features WHERE embedding IS NOT NULL")
                pos = 0
                while True:
                    batch = cur.fetchmany(4096)
                    if not batch:
                        break
                    if matrix is None:
                        matrix = np.empty((total, len(batch[0][1]) // 4), dtype=np.float32)
                    for rk, blob in batch:
                        keys.append(rk)
                        matrix[pos] = np.frombuffer(blob, dtype="<f4")
                        pos += 1
                matrix = matrix[:pos]
                matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), np.float32(1e-9))
                rng = np.random.default_rng(7)
                a, b = rng.integers(0, len(keys), 3000), rng.integers(0, len(keys), 3000)
                median = float(np.median(1 - np.sum(matrix[a] * matrix[b], axis=1))) or 1.0
        finally:
            conn.close()
        _emb_cache.update(keys=keys, matrix=matrix, index={k: i for i, k in enumerate(keys)}, median=median)
        return keys, matrix, _emb_cache["index"], median


def _pca_basis(matrix):
    """Top-128 principal component basis of matrix using fast (D x D) symmetric eigh (50-100x faster than full SVD)."""
    import numpy as np

    n = len(matrix)
    mean = matrix.mean(axis=0)
    sample = matrix[np.random.default_rng(1).choice(n, min(15000, n), replace=False)] - mean
    cov = (sample.T @ sample).astype(np.float64)
    _, vecs = np.linalg.eigh(cov)
    k = min(128, vecs.shape[1])
    return mean, vecs[:, -k:][:, ::-1].T.astype(np.float32)


def _reduced():
    """The sound vectors as 128 standardised principal components (99% of the variance), cached with the matrix."""
    import numpy as np

    with _emb_lock:
        if "reduced" in _emb_cache:
            return _emb_cache["reduced"]
    keys, matrix, _, _ = _embeddings()
    if len(keys) < 500:
        return None
    with _emb_lock:
        if "reduced" in _emb_cache:
            return _emb_cache["reduced"]
        _, basis = _pca_basis(matrix)
        reduced = matrix @ basis.T
        reduced = ((reduced - reduced.mean(axis=0)) / (reduced.std(axis=0) + 1e-9)).astype(np.float32)
        _emb_cache["reduced"] = reduced
        return reduced


def _pca_unit():
    """128-d un-whitened (variance-preserving), L2-normalized PCA projection for spherical clustering & taste."""
    import numpy as np

    with _emb_lock:
        if "pca_unit" in _emb_cache:
            return _emb_cache["pca_unit"]
    keys, matrix, _, _ = _embeddings()
    if len(keys) < 500:
        return None
    with _emb_lock:
        if "pca_unit" in _emb_cache:
            return _emb_cache["pca_unit"]
        mean, basis = _pca_basis(matrix)
        proj = (matrix - mean) @ basis.T
        proj /= np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), np.float32(1e-9))
        _emb_cache["pca_unit"] = proj.astype(np.float32)
        return _emb_cache["pca_unit"]


def has_cached_mood_model(wanted: list[str], top: int = CENTROID_TOP, bonus: float = CENTROID_BONUS) -> bool:
    """True when mood_model_scores already holds a cached result for these wanted moods (avoids scanning track_moods)."""
    want = frozenset(wanted)
    models = _emb_cache.get("mood_models") or {}
    return any(k[0] == want and k[2] == top and k[3] == bonus for k in models)


MOOD_MODEL_MIN = 60  # positives needed to learn what a set of moods sounds like


def mood_model_scores(wanted: list[str], tagged: dict[str, set[str]], top: int = CENTROID_TOP,
                      bonus: float = CENTROID_BONUS) -> tuple[dict[str, float], dict[str, Any]]:
    """Bonus for tracks that *sound* like the wanted moods, learned per request.

    A logistic model on the sound vectors, trained on the tracks Plex tagged: those with two or more of the wanted
    moods (one or more when that is too rare) against the rest. Checked on a held-out 25% (AUC), then applied to
    every track with a vector, so the ~80% of the library without Plex moods takes part too. On 2026-12-20 this
    beat the old centroid-of-seeds bonus on six real requests (AUC 0.53-0.71 -> 0.75-0.87).
    Returns ({}, info) when there is too little to learn from; the caller then falls back to the centroid.
    """
    info: dict[str, Any] = {}
    try:
        import numpy as np

        reduced = _reduced()
        keys, _, index, _ = _embeddings()
        want = set(wanted)
        cache_key = (frozenset(want), len(tagged), top, bonus)
        models = _emb_cache.setdefault("mood_models", {})
        if cache_key in models:  # same moods again (a daypart mix asks the same few sets): no training at all
            return models[cache_key]
        rows = [(index[k], len(m & want)) for k, m in tagged.items() if k in index]
        if reduced is None or not want or len(rows) < 500:
            return {}, {"mood_model": "too little data"}
        idx = np.array([r[0] for r in rows])
        hits = np.array([r[1] for r in rows])
        y = (hits >= 2).astype(float)
        if y.sum() < MOOD_MODEL_MIN:
            y = (hits >= 1).astype(float)
        if y.sum() < MOOD_MODEL_MIN or y.sum() == len(y):
            return {}, {"mood_model": "too few examples", "positives": int(y.sum())}
        test = np.random.default_rng(11).random(len(idx)) < 0.25
        reduced_lab = reduced[idx].astype(float)
        w = _logistic(reduced_lab[~test], y[~test], iterations=10)
        auc = _auc(_score(reduced_lab[test], w), y[test])
        info = {"mood_model": "clap-logistic", "positives": int(y.sum()), "labelled": len(idx),
                "mood_model_auc": round(auc, 3)}
        if not auc >= 0.62:  # no better than a hunch: let the centroid decide
            info["mood_model"] = "too weak"
            return {}, info
        w = _logistic(reduced_lab, y, iterations=10)
        sims = reduced @ w[:-1].astype(np.float32) + w[-1]  # no 57k x 129 float64 temporary
        top = min(top, len(keys))
        best = np.argpartition(-sims, top - 1)[:top]
        lo, hi = float(sims[best].min()), float(sims[best].max())
        span = max(hi - lo, 1e-6)
        result = {keys[i]: bonus * (0.25 + 0.75 * (float(sims[i]) - lo) / span) for i in best}, info
        if len(models) >= 32:
            models.pop(next(iter(models)))
        models[cache_key] = result
        return result
    except Exception as e:
        logger.warning("Mood sound model failed: %s", e)
        return {}, {"mood_model": f"error: {e}"[:120]}


def has_embeddings() -> bool:
    try:
        return len(_embeddings()[0]) > 0
    except Exception:
        return False


def similarity_scores(seed_keys: Iterable[str], top: int = CENTROID_TOP,
                      bonus: float = CENTROID_BONUS) -> dict[str, float]:
    """Bonus for tracks whose sound is close to the centroid of the seeds (0 for the rest)."""
    try:
        import numpy as np

        keys, matrix, index, _ = _embeddings()
        rows = [index[k] for k in seed_keys if k in index]
        if not rows:
            return {}
        centroid = matrix[rows].mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-9)
        sims = matrix @ centroid
        top = min(top, len(keys))
        best = np.argpartition(-sims, top - 1)[:top]
        lo, hi = float(sims[best].min()), float(sims[best].max())
        span = max(hi - lo, 1e-6)
        return {keys[i]: bonus * (0.25 + 0.75 * (float(sims[i]) - lo) / span) for i in best}
    except Exception as e:
        logger.warning("Sound similarity failed: %s", e)
        return {}


def embedding_distances(keys: list[str]) -> dict[tuple[str, str], float]:
    """CLAP distance between every pair in `keys`, scaled so a random pair is ~1.2 (Plex neighbours: < 0.9)."""
    try:

        _, matrix, index, median = _embeddings()
        present = [k for k in dict.fromkeys(keys) if k in index]
        if len(present) < 2:
            return {}
        sub = matrix[[index[k] for k in present]]
        dist = 1 - sub @ sub.T
        out = {}
        for i, a in enumerate(present):
            for j, b in enumerate(present):
                if i != j:
                    out[(a, b)] = 1.2 * max(0.0, float(dist[i, j])) / median
        return out
    except Exception as e:
        logger.warning("Sound distances failed: %s", e)
        return {}


# =============================================================================
# Transitions
# =============================================================================


def camelot_steps(a: str | None, b: str | None) -> int | None:
    """Harmonic distance on the Camelot wheel: 0 same key, 1 compatible (±1 or relative), 2+ clashing."""
    ma = re.fullmatch(r"(\d{1,2})([AB])", a or "")
    mb = re.fullmatch(r"(\d{1,2})([AB])", b or "")
    if not ma or not mb:
        return None
    na, la, nb, lb = int(ma[1]), ma[2], int(mb[1]), mb[2]
    around = min((na - nb) % 12, (nb - na) % 12)
    return around + (0 if la == lb else 1)


def key_sure(f: dict | None) -> bool:
    return bool(f and f.get("camelot") and (f.get("key_conf") or 0) >= KEY_CONFIDENT)


def tempo_jump(a: dict | None, b: dict | None) -> float | None:
    """Relative tempo change (log ratio), counting half/double time as the same groove."""
    if not a or not b or not a.get("bpm") or not b.get("bpm"):
        return None
    if (a.get("bpm_conf") or 0) < BPM_CONFIDENT or (b.get("bpm_conf") or 0) < BPM_CONFIDENT:
        return None
    r = abs(math.log(b["bpm"] / a["bpm"]))
    return min(r, abs(r - math.log(2)))


def transition_penalty(a: dict | None, b: dict | None) -> float:
    """Extra distance for a rough transition: tempo jump, key clash, energy jump. 0 when unknown."""
    if not a or not b:
        return 0.0
    penalty = 0.0
    jump = tempo_jump(a, b)
    if jump is not None:
        penalty += min(0.5, max(0.0, jump - 0.04) * 2.5)  # ~4% drift is free, ~25% costs the max
    steps = camelot_steps(a.get("camelot"), b.get("camelot"))
    if steps is not None and key_sure(a) and key_sure(b):
        if steps <= 1:
            penalty += 0.0
        elif steps == 2:
            # +2 same-letter move is a classic energy boost; relative+step clash costs more
            same_mode = (a.get("camelot", "")[-1:] == b.get("camelot", "")[-1:])
            penalty += 0.15 if same_mode else 0.30
        else:
            penalty += min(0.65, 0.25 + 0.12 * (steps - 2))
    if a.get("energy") is not None and b.get("energy") is not None:
        # energy is now a measured percentile (no longer loudness), so a big jump is a real jolt: 0.6 apart costs ~0.5
        penalty += 1.0 * max(0.0, abs(a["energy"] - b["energy"]) - 0.15)
    return penalty


# =============================================================================
# Energy arcs
# =============================================================================

ARCS = {
    "build": "start calm and build up energy towards the end",
    "wind_down": "start with some energy and wind down to calm, quiet tracks at the end",
    "peak": "start mid-tempo, peak around two thirds in, then ease off a little",
    "high": "keep the energy high and steady from start to finish, no slow tracks",
    "steady": "keep a steady, even energy throughout",
}
ARC_NL = {"build": "opbouwend", "wind_down": "afbouwend", "peak": "met piek", "high": "hoog en strak",
          "steady": "gelijkmatig"}
DAYPART_ARC = {"ochtend": "build", "middag": "steady", "avond": "peak", "nacht": "wind_down"}
ARC_WEIGHT = 0.6  # a tendency, not a staircase: at 1.2 the 23:00 run became a strict 0.91→0.25 slope and transitions barely counted


def arc_for(arc: str | None, daypart: str | None) -> str | None:
    """Resolve the request's energy_arc ('auto', 'none' or an arc) to an arc or None."""
    if arc in ARCS:
        return arc
    if arc in (None, "", "auto") and daypart:
        return DAYPART_ARC.get(daypart)
    return None


def arc_target(arc: str, pos: float) -> float:
    """Wanted energy (0 = the calmest track of this playlist, 1 = the most energetic) at position 0..1."""
    if arc == "build":
        return 0.1 + 0.85 * pos
    if arc == "wind_down":
        return 0.85 - 0.8 * pos
    if arc == "peak":
        return 0.3 + 0.7 * pos / 0.65 if pos <= 0.65 else 1.0 - 0.5 * (pos - 0.65) / 0.35
    if arc == "high":
        return 0.75 + 0.2 * math.sin(pos * math.pi)
    return 0.5


WAVE = 0.07  # calibrated zigzag around the arc: alternates energy without fighting transition_penalty


def wave_target(arc: str, pos: float, position: int, wave: float = 0.0) -> float:
    """arc_target with every other track a little above and below the line (wave = 0: the plain arc)."""
    target = arc_target(arc, pos) + (wave if position % 2 else -wave)
    return min(1.0, max(0.0, target))


def energy_rank(values: dict[str, float]) -> dict[str, float]:
    """Each track's energy as a rank within the playlist, 0..1."""
    order = sorted(values, key=lambda k: values[k])
    n = max(len(order) - 1, 1)
    return {k: i / n for i, k in enumerate(order)}


# =============================================================================
# Describing a track to the AI
# =============================================================================


# Measured 2026-12-23: Paul Desmond and Einaudi score 0.56-0.90, Nat King Cole, Queen and Dylan below 0.5
INSTRUMENTAL = 0.55
INSTRUMENTAL_SURE = 0.7
_NO_VOCALS = re.compile(r"\b(?:zonder (?:zang|vocalen|vocals|stem(?:men)?|gezang)|geen (?:zang|vocalen|vocals|gezang)|"
                        r"instrumenta(?:al|le|l)|no (?:vocals|singing|voices)|without (?:vocals|singing|voices))\b", re.I)
_NOT_THAT = re.compile(r"\b(?:niet|not|geen|no|non)[ -]+(?:te |too )?instrumenta(?:al|le|l)\b", re.I)


def wants_no_vocals(prompt: str | None) -> bool:
    return bool(prompt) and bool(_NO_VOCALS.search(_NOT_THAT.sub(" ", prompt)))


def without_vocals(keys: Iterable[str]) -> set[str]:
    """The keys of these tracks that measure as instrumental (single SQL scan instead of 85 chunks)."""
    wanted = set(keys)
    if not wanted:
        return set()
    conn = _conn()
    try:
        rows = conn.execute("SELECT rating_key FROM audio_features WHERE instrumental >= ?", (INSTRUMENTAL,))
        return {r[0] for r in rows if r[0] in wanted}
    finally:
        conn.close()


def describe(f: dict | None) -> str:
    if not f:
        return ""
    parts = []
    if f.get("bpm") and (f.get("bpm_conf") or 0) >= BPM_CONFIDENT:
        parts.append(f"{round(f['bpm'])} bpm")
    e = f.get("energy")
    if e is not None:
        parts.append("low energy" if e < 0.33 else "high energy" if e > 0.67 else "mid energy")
    v = f.get("valence")
    if v is not None and (v < 0.3 or v > 0.7):
        parts.append("dark" if v < 0.3 else "bright")
    if (f.get("acoustic") or 0) > 0.75:
        parts.append("acoustic")
    if (f.get("instrumental") or 0) >= INSTRUMENTAL_SURE:
        parts.append("instrumental")
    return ", ".join(parts)
