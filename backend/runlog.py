"""Run logs: one JSON line per playlist run, per refresh and per listening report (fork addition).

The point is to improve the playlists over time: every run records what went in (request, moment, weather,
energy arc), what happened at each stage (pool size, moods, feedback, LLM tokens, matches, ordering) with
timings, and what came out (tracks with reason, tempo, key, energy). When the next refresh replaces the
playlist, its listening report is logged with the same run_id, so picks can be compared with what was skipped.
`tools/analyse_runs.py` reads them.

Files live in LOG_DIR (default data/logs): runs.jsonl, refreshes.jsonl, feedback.jsonl, plays.jsonl and
mediasage.log for the ordinary log. Each JSONL file rotates at 20 MB and keeps four old copies.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_BYTES = 20 * 1024 * 1024
KEEP = 4
_TAIL_CHUNK = 65536
_lock = threading.Lock()


def log_dir() -> Path:
    from backend import library_cache

    d = Path(os.environ.get("LOG_DIR") or library_cache.DATA_DIR / "logs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rotate(path: Path) -> None:
    if not path.exists() or path.stat().st_size < MAX_BYTES:
        return
    for i in range(KEEP - 1, 0, -1):
        older = path.with_suffix(f".{i}.jsonl")
        if older.exists():
            older.replace(path.with_suffix(f".{i + 1}.jsonl"))
    path.replace(path.with_suffix(".1.jsonl"))


def _iter_lines_reversed(path: Path):
    """Yield lines from EOF to BOF in fixed-size chunks so large JSONL files are never read wholly into RAM."""
    if not path.exists():
        return
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        carry = b""
        while pos > 0:
            read_size = min(_TAIL_CHUNK, pos)
            pos -= read_size
            f.seek(pos)
            chunk = f.read(read_size) + carry
            lines = chunk.split(b"\n")
            carry = lines[0]
            for raw in reversed(lines[1:]):
                if raw:
                    yield raw.decode("utf-8", errors="replace")
        if carry:
            yield carry.decode("utf-8", errors="replace")


def write(kind: str, record: dict[str, Any]) -> None:
    """Append one record to <kind>.jsonl. Never raises: logging must not break a run."""
    try:
        path = log_dir() / f"{kind}.jsonl"
        line = json.dumps({"at": _now(), **record}, ensure_ascii=False, default=str)
        with _lock:
            _rotate(path)
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:  # pragma: no cover - disk full, read-only mount
        logger.warning("Run log %s not written: %s", kind, e)


def read(kind: str, limit: int = 50, **match: Any) -> list[dict[str, Any]]:
    """The newest `limit` records of <kind>.jsonl (newest first), continuing into rotated .1/.2 copies."""
    base = log_dir() / f"{kind}.jsonl"
    files = [base] + [base.with_suffix(f".{i}.jsonl") for i in range(1, KEEP + 1)]
    out: list[dict[str, Any]] = []
    filters = [(k, v) for k, v in match.items() if v is not None]
    with _lock:
        for path in files:
            if not path.exists():
                continue
            for line in _iter_lines_reversed(path):
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if all(rec.get(k) == v for k, v in filters):
                    out.append(rec)
                    if len(out) >= limit:
                        return out
    return out


def recent_tracks(hours: float = 36, now: datetime | None = None) -> list[dict[str, Any]]:
    """Every track a successful run put in a playlist in the last `hours`: rating_key, artist, title, run.

    Each schedule already avoids its own previous run; this keeps the favourites from turning up in every
    playlist of the same day (on 2026-12-20 one song was in all three)."""
    ref = now or datetime.now(timezone.utc)
    cutoff = ref - timedelta(hours=hours)
    out: list[dict[str, Any]] = []
    for rec in read("runs", limit=1000):
        try:
            at = datetime.fromisoformat(rec.get("at", ""))
        except ValueError:
            continue
        if at < cutoff:
            break
        if rec.get("outcome") == "ok" and not rec.get("test"):  # "test": a trial, nobody heard it
            out += [{"rating_key": str(t.get("rating_key") or ""), "artist": t.get("artist"), "title": t.get("title"),
                     "run": rec.get("run_id"), "schedule": rec.get("schedule"),
                     "schedule_id": rec.get("schedule_id"), "title_run": rec.get("title"),
                     "hours_ago": (ref - at).total_seconds() / 3600}
                    for t in rec.get("tracks") or []]
    return out


def recent_track_keys(hours: float = 36, now: datetime | None = None) -> set[str]:
    return {t["rating_key"] for t in recent_tracks(hours, now) if t["rating_key"]}


class Trace:
    """Collects one generation run: stages with timings, then written as a single line."""

    def __init__(self, kind: str = "runs", **meta: Any) -> None:
        self.kind = kind
        self.run_id = uuid.uuid4().hex[:12]
        self.record: dict[str, Any] = {"run_id": self.run_id, "started": _now(), **meta, "stages": []}
        self._t0 = self._last = time.monotonic()
        self.done = False

    def stage(self, name: str, **data: Any) -> None:
        now = time.monotonic()
        self.record["stages"].append({"stage": name, "at_s": round(now - self._t0, 2),
                                      "took_s": round(now - self._last, 2), **data})
        self._last = now

    def set(self, **data: Any) -> None:
        self.record.update(data)

    def finish(self, outcome: str, error: str | None = None, exc: BaseException | None = None, **data: Any) -> None:
        if self.done:
            return
        self.done = True
        self.record.update(data, outcome=outcome, duration_s=round(time.monotonic() - self._t0, 2))
        if error:
            self.record["error"] = error
        if exc is not None:
            self.record["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        write(self.kind, self.record)
        level = logging.INFO if outcome == "ok" else logging.WARNING
        logger.log(level, "Run %s %s in %.1fs%s", self.run_id, outcome, self.record["duration_s"],
                   f": {error}" if error else "")


def setup_file_logging() -> None:
    """The ordinary log also to data/logs/mediasage.log (5 MB x 5), with time, level and module."""
    root = logging.getLogger()
    if any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        return
    try:
        handler = RotatingFileHandler(log_dir() / "mediasage.log", maxBytes=5 * 1024 * 1024, backupCount=5,
                                      encoding="utf-8")
    except OSError as e:  # pragma: no cover
        logger.warning("No log file: %s", e)
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    handler.setLevel(logging.INFO)
    root.addHandler(handler)
