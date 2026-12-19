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

Optional: without the file (AUDIO_FEATURES_DB, default data/analyzer-features.db) nothing changes.
"""

from __future__ import annotations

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
BPM_CONFIDENT = 0.3
MOOD_TAG_MIN = 0.6           # analyzer mood score (0-1) from which it counts as a tag
CENTROID_TOP = 2500          # tracks that get a similarity bonus
CENTROID_BONUS = 2.0         # bonus for the most similar track (a mood match scores 1 per mood)
ANALYZER_MOODS = {"relaxed": "Relaxed", "happy": "Happy", "sad": "Sad", "danceable": "Danceable",
                  "party": "Party", "aggressive": "Aggressive"}

_lock = threading.Lock()
_emb_cache: dict[str, Any] = {}


def source_path() -> Path:
    return Path(os.environ.get("AUDIO_FEATURES_DB") or (library_cache.DATA_DIR / "analyzer-features.db"))


# =============================================================================
# Schema
# =============================================================================


def _ensure(conn) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS audio_features (
            rating_key TEXT PRIMARY KEY,
            bpm REAL, bpm_conf REAL, camelot TEXT,
            energy REAL, valence REAL, dance REAL, acoustic REAL, instrumental REAL,
            loudness REAL, popularity INTEGER,
            embedding BLOB
        );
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


def import_features(force: bool = False) -> dict[str, Any]:
    """Match the analyzer file to the cached library and store the features. Never raises."""
    src = source_path()
    if not src.exists():
        return {"success": False, "error": f"No analyzer file at {src}"}
    if not _lock.acquire(blocking=False):
        return {"success": False, "error": "Import already running"}
    try:
        mtime = src.stat().st_mtime
        conn = _conn()
        try:
            library = conn.execute("SELECT rating_key, artist, title, album, duration_ms FROM tracks").fetchall()
            state = conn.execute("SELECT * FROM audio_sync WHERE id = 1").fetchone()
        finally:
            conn.close()
        if (not force and state and state["source_mtime"] == mtime
                and state["library_tracks"] == len(library)):
            return {"success": True, "skipped": True, "matched": state["matched"]}

        s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        index: dict[tuple[str, str], list[tuple]] = {}
        for row in s.execute("""SELECT album, duration, bpm, bpm_conf, camelot, energy, valence, dance, acoustic,
                                       instrumental, loudness, popularity, tags, moods, embedding, artist, title
                                FROM features"""):
            t = norm_title(row[16])
            for a in {norm_artist(row[15]), primary_artist(row[15])}:
                if a and t:
                    index.setdefault((a, t), []).append(row)
        s.close()

        features, tags = [], []
        for rk, artist, title, album, duration_ms in library:
            t = norm_title(title)
            cands = index.get((norm_artist(artist), t)) or index.get((primary_artist(artist), t))
            if not cands:
                continue
            c = _best(cands, album, duration_ms / 1000 if duration_ms else None)
            features.append((rk, *c[2:12], c[14]))
            for tag in json.loads(c[12]) if c[12] else []:
                tags.append((rk, tag))
            for mood, value in (json.loads(c[13]) if c[13] else {}).items():
                if mood in ANALYZER_MOODS and value is not None and value >= MOOD_TAG_MIN:
                    tags.append((rk, ANALYZER_MOODS[mood]))

        conn = _conn()
        try:
            conn.execute("DELETE FROM audio_features")
            conn.execute("DELETE FROM audio_tags")
            conn.executemany("INSERT OR REPLACE INTO audio_features VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", features)
            conn.executemany("INSERT OR IGNORE INTO audio_tags VALUES (?, ?)", tags)
            embedded = sum(1 for f in features if f[-1])
            conn.execute(
                "INSERT OR REPLACE INTO audio_sync VALUES (1, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), mtime, len(library), len(features), embedded),
            )
            conn.commit()
        finally:
            conn.close()
        _emb_cache.clear()
        logger.info("Audio features: %d of %d library tracks matched (%d with a sound vector, %d tags)",
                    len(features), len(library), embedded, len(tags))
        return {"success": True, "matched": len(features), "embedded": embedded, "library": len(library)}
    except Exception as e:
        logger.exception("Audio feature import failed")
        return {"success": False, "error": str(e)}
    finally:
        _lock.release()


def import_if_due() -> None:
    """after_sync hook / startup. Never raises."""
    try:
        import_features()
    except Exception:
        logger.exception("Audio feature import step failed")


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
    }


# =============================================================================
# Reading features
# =============================================================================

_FIELDS = ("bpm", "bpm_conf", "camelot", "energy", "valence", "dance", "acoustic", "instrumental",
           "loudness", "popularity")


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
    if "matrix" in _emb_cache:
        return _emb_cache["keys"], _emb_cache["matrix"], _emb_cache["index"], _emb_cache["median"]
    import numpy as np

    conn = _conn()
    try:
        rows = conn.execute("SELECT rating_key, embedding FROM audio_features WHERE embedding IS NOT NULL").fetchall()
    finally:
        conn.close()
    keys = [r[0] for r in rows]
    if not keys:
        matrix = np.zeros((0, 512), dtype=np.float32)
        median = 1.0
    else:
        matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(len(rows), -1).copy()
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)
        rng = np.random.default_rng(7)
        a, b = rng.integers(0, len(keys), 3000), rng.integers(0, len(keys), 3000)
        median = float(np.median(1 - np.sum(matrix[a] * matrix[b], axis=1))) or 1.0
    _emb_cache.update(keys=keys, matrix=matrix, index={k: i for i, k in enumerate(keys)}, median=median)
    return keys, matrix, _emb_cache["index"], median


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
    if steps is not None and (a.get("bpm_conf") or 0) >= BPM_CONFIDENT and (b.get("bpm_conf") or 0) >= BPM_CONFIDENT:
        penalty += 0.0 if steps <= 1 else min(0.3, 0.1 * (steps - 1))
    if a.get("energy") is not None and b.get("energy") is not None:
        penalty += 0.6 * max(0.0, abs(a["energy"] - b["energy"]) - 0.1)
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
ARC_WEIGHT = 1.2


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


def energy_rank(values: dict[str, float]) -> dict[str, float]:
    """Each track's energy as a rank within the playlist, 0..1."""
    order = sorted(values, key=lambda k: values[k])
    n = max(len(order) - 1, 1)
    return {k: i / n for i, k in enumerate(order)}


# =============================================================================
# Describing a track to the AI
# =============================================================================


def describe(f: dict | None) -> str:
    if not f:
        return ""
    parts = []
    if f.get("bpm") and (f.get("bpm_conf") or 0) >= BPM_CONFIDENT:
        parts.append(f"{round(f['bpm'])} bpm")
    e = f.get("energy")
    if e is not None:
        parts.append("low energy" if e < 0.45 else "high energy" if e > 0.72 else "mid energy")
    v = f.get("valence")
    if v is not None and (v < 0.3 or v > 0.7):
        parts.append("dark" if v < 0.3 else "bright")
    if (f.get("acoustic") or 0) > 0.75:
        parts.append("acoustic")
    if (f.get("instrumental") or 0) > 0.8:
        parts.append("instrumental")
    return ", ".join(parts)
