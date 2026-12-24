"""Scheduled playlist refresh: regenerate a saved playlist daily or weekly and replace its tracks.

Every run calls the LLM, so it costs what generating the playlist by hand costs. To keep that in check a
failed run waits for its next slot, MAX_FAILURES failures in a row pause the schedule, and runs missed
while the app was down happen once. main.py calls run_due() every minute.
"""

import json
import re
import logging
import secrets
import time
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator
from zoneinfo import ZoneInfo

from backend import library_cache
from backend.config import get_config, get_current_media_client
from backend.generator import generate_playlist_stream
from backend.llm_client import get_llm_client
from backend.models import GenerateRequest

logger = logging.getLogger(__name__)

MAX_FAILURES = 3
STALE_RUN = timedelta(hours=1)  # A run marked as running for longer than this died with its process
RUNS_PER_MONTH = {"daily": 365 / 12, "weekly": 52 / 12, "dayparts": 4 * 365 / 12}
# Fork addition: "dayparts" runs an hour before each daypart (06, 12, 18, 00) and fills the playlist for it
DAYPART_RUN_HOURS = (5, 11, 17, 23)


class ScheduleError(Exception):
    """A run failed. The message is shown to the user; cost is what the run spent anyway."""

    def __init__(self, message: str, cost: float = 0.0):
        super().__init__(message)
        self.cost = cost


class ScheduleSkipped(Exception):
    """The run doesn't apply right now and isn't a failure."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def next_run_at(frequency: str, hour: int, weekday: int, tz_name: str, after: datetime | None = None) -> datetime:
    """The first slot after `after` (default: now), in UTC. hour is local to tz_name; weekday 0 is Monday."""
    try:
        zone = ZoneInfo(tz_name)
    except Exception:
        zone = ZoneInfo("UTC")
    local = (after or _now()).astimezone(zone)
    if frequency == "dayparts":
        for days in (0, 1):
            for h in DAYPART_RUN_HOURS:
                slot = (local + timedelta(days=days)).replace(hour=h, minute=0, second=0, microsecond=0)
                if slot > local:
                    return slot.astimezone(timezone.utc)
    slot = local.replace(hour=hour, minute=0, second=0, microsecond=0)
    if frequency == "weekly":
        slot += timedelta(days=(weekday - slot.weekday()) % 7)
    if slot <= local:
        slot += timedelta(days=7 if frequency == "weekly" else 1)
    return slot.astimezone(timezone.utc)


def is_paid_provider() -> bool:
    return get_config().llm.provider not in ("ollama", "custom")


# =============================================================================
# Storage
# =============================================================================


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    conn = library_cache.ensure_db_initialized()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _to_dict(row: sqlite3.Row) -> dict[str, Any]:
    schedule = dict(row)
    schedule["request"] = json.loads(schedule["request"])
    schedule["prompt"] = schedule["request"].get("prompt") or ""
    schedule["enabled"] = bool(schedule["enabled"])
    since = schedule["running_since"]
    schedule["is_running"] = bool(since) and _now() - datetime.fromisoformat(since) < STALE_RUN
    schedule["cost_per_month"] = schedule["cost_per_run"] * RUNS_PER_MONTH[schedule["frequency"]]
    return schedule


def list_schedules() -> list[dict[str, Any]]:
    with _db() as conn:
        rows = conn.execute("SELECT * FROM schedules ORDER BY playlist_title COLLATE NOCASE").fetchall()
    return [_to_dict(row) for row in rows]


def get_schedule(schedule_id: str) -> dict[str, Any] | None:
    with _db() as conn:
        row = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    return _to_dict(row) if row else None


def create_schedule(
    *,
    playlist_id: str,
    playlist_title: str,
    server_id: str | None,
    request: dict[str, Any],
    frequency: str,
    hour: int,
    weekday: int = 0,
    tz_name: str = "UTC",
    cost_per_run: float = 0.0,
) -> dict[str, Any]:
    """Schedule a playlist, replacing any schedule it already has."""
    schedule_id = secrets.token_hex(8)
    upcoming = next_run_at(frequency, hour, weekday, tz_name).isoformat()
    with _db() as conn:
        conn.execute("DELETE FROM schedules WHERE playlist_id = ? AND server_id IS ?", (playlist_id, server_id))
        conn.execute(
            """INSERT INTO schedules
               (id, playlist_id, playlist_title, server_id, request, frequency, weekday, hour, timezone,
                next_run_at, cost_per_run)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                schedule_id, playlist_id, playlist_title, server_id, json.dumps(request), frequency, weekday,
                hour, tz_name, upcoming, cost_per_run,
            ),
        )
    logger.info("Scheduled %s refresh of playlist '%s'", frequency, playlist_title)
    return get_schedule(schedule_id)


def update_schedule(
    schedule_id: str,
    *,
    enabled: bool | None = None,
    frequency: str | None = None,
    hour: int | None = None,
    weekday: int | None = None,
    tz_name: str | None = None,
) -> dict[str, Any] | None:
    """Pause, resume or retime a schedule; None leaves a value as it is.

    Resuming clears the failure count, and resuming or retiming waits for the next slot.
    """
    schedule = get_schedule(schedule_id)
    if not schedule:
        return None
    timing = {"frequency": frequency, "hour": hour, "weekday": weekday, "timezone": tz_name}
    fields: dict[str, Any] = {column: value for column, value in timing.items() if value is not None}
    if fields or enabled:
        fields["next_run_at"] = _next_slot({**schedule, **fields})
    if enabled is not None:
        fields["enabled"] = int(enabled)
    if enabled:
        fields.update(failures=0, paused_reason=None)
    if fields:
        _write(schedule_id, fields)
    return get_schedule(schedule_id)


# Generation fields a schedule's request may change (fork addition)
EDITABLE_REQUEST_FIELDS = (
    "prompt", "genres", "decades", "include_untagged", "artists", "exclude_artists", "track_count",
    "exclude_live", "min_rating", "max_tracks_to_ai", "seasonal", "moment_weekday", "moment_daypart",
    "use_weather", "moment_auto", "moment_title", "energy_arc",
)
# Request fields that only steer the scheduler, not the generation
_NOT_FOR_GENERATION = {"keep_keys", "leave_out_keys", "seed_track", "moment_title"}
_MOMENT_SUFFIX = re.compile(r"\s·\s\S+(?:ochtend|middag|avond|nacht)$", re.IGNORECASE)


def moment_title(current: str, label: str) -> str:
    """'Dagdeelmix · Zaterdagavond' -> 'Dagdeelmix · Zondagochtend' (the base name is kept)."""
    base = _MOMENT_SUFFIX.sub("", current).strip() or current
    return f"{base} · {label}" if label else base


def update_request(schedule_id: str, changes: dict[str, Any]) -> dict[str, Any] | None:
    """Change what a schedule generates (prompt, filters, size, season); validated as a GenerateRequest."""
    schedule = get_schedule(schedule_id)
    if not schedule:
        return None
    unknown = set(changes) - set(EDITABLE_REQUEST_FIELDS)
    if unknown:
        raise ValueError(f"Cannot change: {', '.join(sorted(unknown))}")
    merged = {**schedule["request"], **changes}
    # Answers to refinement questions belong to the old prompt
    if "prompt" in changes and changes["prompt"] != schedule["request"].get("prompt"):
        merged["refinement_answers"] = None
        merged["refinement_questions"] = None
    request = GenerateRequest(**merged).model_dump(exclude={"seed_track", "additional_notes"})
    _write(schedule_id, {"request": json.dumps(request)})
    return get_schedule(schedule_id)


def rename(schedule_id: str, title: str) -> dict[str, Any] | None:
    """Rename the playlist in the media server, the Roon file and the schedule."""
    from backend import roon_export

    schedule = get_schedule(schedule_id)
    if not schedule:
        return None
    title = title.strip()
    if not title:
        raise ValueError("A playlist needs a title")
    if title == schedule["playlist_title"]:
        return schedule
    media_client = get_current_media_client()
    if not media_client or not hasattr(media_client, "rename_playlist"):
        raise ScheduleError("Renaming needs a connected Plex server")
    media_client.rename_playlist(schedule["playlist_id"], title)
    roon_export.rename_playlist(schedule["playlist_title"], title)
    _write(schedule_id, {"playlist_title": title})
    return get_schedule(schedule_id)


def delete_playlist_everywhere(schedule: dict[str, Any]) -> dict[str, bool]:
    """Delete the playlist itself from the media server and Roon (the schedule is deleted separately)."""
    from backend import roon_export

    media_client = get_current_media_client()
    plex = False
    if media_client and hasattr(media_client, "delete_playlist"):
        plex = media_client.delete_playlist(schedule["playlist_id"])
    return {"media_server": plex, "roon": roon_export.delete_playlist(schedule["playlist_title"])}


def delete_schedule(schedule_id: str) -> bool:
    with _db() as conn:
        _ensure_runs(conn)
        conn.execute("DELETE FROM schedule_runs WHERE schedule_id = ?", (schedule_id,))
        return conn.execute("DELETE FROM schedules WHERE id = ?", (schedule_id,)).rowcount > 0


# Fork addition: how many earlier runs a refresh stays away from (a daypart mix runs 4x a day)
# Runs of its own whose tracks a playlist stays away from: about a week (dayparts run four times a day)
RECENT_RUNS = {"dayparts": 28, "daily": 7, "weekly": 2}


_RUN_COLUMNS = {"label": "TEXT", "cost": "REAL", "duration_s": "REAL", "reasons": "TEXT", "report": "TEXT",
                "run_id": "TEXT"}


def _ensure_runs(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS schedule_runs (
        schedule_id TEXT NOT NULL, run_at TEXT NOT NULL, keys TEXT NOT NULL)""")
    have = {row[1] for row in conn.execute("PRAGMA table_info(schedule_runs)")}
    for column, kind in _RUN_COLUMNS.items():
        if column not in have:
            conn.execute(f"ALTER TABLE schedule_runs ADD COLUMN {column} {kind}")


def record_run(schedule_id: str, keys: list[str], keep: int = 30, *, label: str = "", cost: float = 0.0,
               duration_s: float | None = None, reasons: dict[str, str] | None = None, run_id: str = "") -> None:
    """Remember a run: its tracks (to stay away from next time), the AI's reason per track, cost and duration."""
    with _db() as conn:
        _ensure_runs(conn)
        conn.execute(
            "INSERT INTO schedule_runs (schedule_id, run_at, keys, label, cost, duration_s, reasons, run_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (schedule_id, _now().isoformat(), json.dumps(keys), label, cost, duration_s, json.dumps(reasons or {}),
             run_id),
        )
        conn.execute(
            """DELETE FROM schedule_runs WHERE schedule_id = ? AND run_at NOT IN (
                   SELECT run_at FROM schedule_runs WHERE schedule_id = ? ORDER BY run_at DESC LIMIT ?)""",
            (schedule_id, schedule_id, keep),
        )


def attach_report(schedule_id: str, report: dict[str, Any]) -> None:
    """Store how the newest run was listened to (just before a refresh replaces it)."""
    slim = {k: v for k, v in report.items() if not k.endswith("_keys")}
    with _db() as conn:
        _ensure_runs(conn)
        conn.execute(
            """UPDATE schedule_runs SET report = ? WHERE schedule_id = ? AND run_at = (
                   SELECT MAX(run_at) FROM schedule_runs WHERE schedule_id = ?)""",
            (json.dumps(slim), schedule_id, schedule_id),
        )


def history(schedule_id: str, limit: int = 12) -> list[dict[str, Any]]:
    """Runs newest first: when, moment, tracks, cost, duration, and how it was listened to."""
    with _db() as conn:
        _ensure_runs(conn)
        rows = conn.execute(
            "SELECT * FROM schedule_runs WHERE schedule_id = ? ORDER BY run_at DESC LIMIT ?", (schedule_id, limit)
        ).fetchall()
    out = []
    for row in rows:
        r = dict(row)
        out.append({
            "run_at": r["run_at"], "label": r.get("label") or "", "tracks": len(json.loads(r["keys"])),
            "cost": r.get("cost") or 0.0, "duration_s": r.get("duration_s"),
            "report": json.loads(r["report"]) if r.get("report") else None,
        })
    return out


def latest_reasons(schedule_id: str) -> dict[str, str]:
    with _db() as conn:
        _ensure_runs(conn)
        row = conn.execute(
            "SELECT reasons FROM schedule_runs WHERE schedule_id = ? ORDER BY run_at DESC LIMIT 1", (schedule_id,)
        ).fetchone()
    return json.loads(row[0]) if row and row[0] else {}


def recent_run_keys(schedule_id: str, runs: int) -> list[str]:
    """The tracks of a schedule's last `runs` runs, newest first."""
    with _db() as conn:
        _ensure_runs(conn)
        rows = conn.execute(
            "SELECT keys FROM schedule_runs WHERE schedule_id = ? ORDER BY run_at DESC LIMIT ?", (schedule_id, runs)
        ).fetchall()
    return list(dict.fromkeys(k for row in rows for k in json.loads(row[0])))


def _next_slot(schedule: dict[str, Any]) -> str:
    return next_run_at(
        schedule["frequency"], schedule["hour"], schedule["weekday"], schedule["timezone"]
    ).isoformat()


def _write(schedule_id: str, fields: dict[str, Any]) -> None:
    assignments = ", ".join(f"{column} = ?" for column in fields)
    with _db() as conn:
        conn.execute(f"UPDATE schedules SET {assignments} WHERE id = ?", [*fields.values(), schedule_id])


def claim(schedule_id: str, only_if_due: bool = False) -> bool:
    """Mark a schedule as running, in one UPDATE so two workers can't both start the same run."""
    now = _now()
    query = "UPDATE schedules SET running_since = ? WHERE id = ? AND (running_since IS NULL OR running_since < ?)"
    params: list[Any] = [now.isoformat(), schedule_id, (now - STALE_RUN).isoformat()]
    if only_if_due:
        query += " AND enabled = 1 AND next_run_at <= ?"
        params.append(now.isoformat())
    with _db() as conn:
        return conn.execute(query, params).rowcount > 0


# =============================================================================
# Running
# =============================================================================


def _generate(
    request: GenerateRequest, avoid_keys: list[str] | None = None, reasons: dict[str, str] | None = None,
    log_context: dict | None = None, info: dict | None = None,
) -> tuple[list[str], str, float, str]:
    """Run a generation to the end. Returns (rating keys, narrative, estimated cost, moment label or "").

    avoid_keys (fork addition): the playlist's current tracks, so a refresh brings new music.
    """
    rating_keys: list[str] = []
    complete: dict[str, Any] | None = None
    params = request.model_dump(exclude=_NOT_FOR_GENERATION)
    for chunk in generate_playlist_stream(**params, save_to_history=False, avoid_keys=avoid_keys,
                                          log_context=log_context):
        # Each chunk is one SSE event: "event: <name>\ndata: <json>\n\n"
        event, _, data = chunk.partition("\ndata: ")
        if not data:
            continue
        event, data = event.removeprefix("event: "), json.loads(data)
        if event == "error":
            raise ScheduleError(data.get("message") or "Generation failed")
        if event == "tracks":
            rating_keys.extend(track["rating_key"] for track in data["batch"])
        elif event == "narrative" and reasons is not None:
            reasons.update(data.get("track_reasons") or {})
        elif event == "complete":
            complete = data
            if info is not None:
                info["run_id"] = data.get("run_id", "")
    if complete is None or not rating_keys:
        raise ScheduleError("Generation ended without a playlist")
    narrative = complete.get("narrative") or ""
    if complete.get("moment_label"):
        narrative = f"{complete['moment_label']} · {narrative}"
    return rating_keys, narrative, complete.get("estimated_cost") or 0.0, complete.get("moment_label") or ""


def _latest_run_id(schedule_id: str) -> str:
    with _db() as conn:
        _ensure_runs(conn)
        row = conn.execute("SELECT run_id FROM schedule_runs WHERE schedule_id = ? ORDER BY run_at DESC LIMIT 1",
                           (schedule_id,)).fetchone()
    return (row[0] if row else "") or ""


def _refresh(schedule: dict[str, Any], detail: dict[str, Any] | None = None) -> tuple[int, float]:
    """Regenerate the playlist and replace its tracks. Returns (track count, cost).

    detail (fork addition) collects what happened, for the run log (data/logs/refreshes.jsonl)."""
    detail = {} if detail is None else detail
    media_client = get_current_media_client()
    if not media_client or not media_client.is_connected():
        raise ScheduleError("Media server not connected")
    if media_client.get_machine_identifier() != schedule["server_id"]:
        raise ScheduleSkipped("This schedule was created on a different media server")
    if not get_llm_client():
        raise ScheduleError("No AI provider is configured")
    # Before generating, so a deleted playlist doesn't cost an LLM call every run
    if not any(p.rating_key == schedule["playlist_id"] for p in media_client.get_playlists()):
        raise ScheduleError("The playlist was not found on the media server. Delete this schedule if it is gone.")

    previous: list[str] = []
    if hasattr(media_client, "get_playlist_track_keys"):
        try:
            previous = media_client.get_playlist_track_keys(schedule["playlist_id"])
        except Exception as e:
            logger.warning("Could not read the playlist's current tracks: %s", e)
    # Fork addition: how the finished playlist was listened to (ListenBrainz) feeds the next one
    from backend import listening

    if previous and listening.enabled():
        try:
            listening.sync(force=True)
            report = listening.playlist_report(previous, schedule.get("last_run_at"))
            listening.record_report(schedule["id"], schedule.get("last_run_at"), report)
            attach_report(schedule["id"], report)
            # Fork addition: the report against the run that made those tracks (same run_id as runs.jsonl)
            from backend import runlog

            runlog.write("feedback", {"schedule_id": schedule["id"], "schedule": schedule["playlist_title"],
                                      "run_id": _latest_run_id(schedule["id"]), "since": schedule.get("last_run_at"),
                                      **report})
            detail["previous_report"] = {k: v for k, v in report.items() if not k.endswith("_keys")}
            logger.info("'%s' since its last run: %d of %d heard, %d skipped", schedule["playlist_title"],
                        report["heard"], report["total"], report["skipped"])
        except Exception as e:
            logger.warning("Listening report for '%s' failed: %s", schedule["playlist_title"], e)
    # ...stays away from the tracks of the last few runs, not just the current one, and from thumbs-down tracks
    recent = recent_run_keys(schedule["id"], RECENT_RUNS.get(schedule["frequency"], 2))
    banned = listening.banned(schedule["id"])
    avoid = list(dict.fromkeys(previous + recent + banned))
    detail.update(previous=len(previous), recent_runs=len(recent), banned=len(banned), avoid=len(avoid))
    request = GenerateRequest(**schedule["request"])
    started = time.monotonic()
    reasons: dict[str, str] = {}
    info: dict[str, Any] = {}
    rating_keys, narrative, cost, label = _generate(
        request, avoid, reasons,
        log_context={"source": "schedule", "schedule_id": schedule["id"], "schedule": schedule["playlist_title"],
                     "frequency": schedule["frequency"]},
        info=info)
    detail.update(run_id=info.get("run_id", ""), tracks=len(rating_keys), label=label,
                  generate_s=round(time.monotonic() - started, 1))
    # Fork addition: a rolling daypart playlist carries the moment in its name (Plex and the Roon file)
    if request.moment_auto and request.moment_title and label:
        new_title = moment_title(schedule["playlist_title"], label)
        if new_title != schedule["playlist_title"]:
            try:
                rename(schedule["id"], new_title)
                schedule["playlist_title"] = new_title
            except Exception as e:
                logger.warning("Renaming '%s' for the daypart failed: %s", schedule["playlist_title"], e)
    result = media_client.update_playlist(schedule["playlist_id"], rating_keys, "replace", narrative)
    if not result.get("success"):
        raise ScheduleError(f"Could not update the playlist: {result.get('error') or 'unknown error'}", cost)
    record_run(schedule["id"], rating_keys, label=label, cost=cost, duration_s=round(time.monotonic() - started, 1),
               reasons={k: v for k, v in reasons.items() if k in set(rating_keys)}, run_id=info.get("run_id", ""))
    # Fork addition: a cover made of the playlist's own album art (with the moment on it)
    try:
        from backend import covers

        base = _MOMENT_SUFFIX.sub("", schedule["playlist_title"]).strip()
        covers.update(media_client, schedule["playlist_id"], rating_keys, label or base, base if label else "")
        detail["cover"] = True
    except Exception as e:
        logger.warning("Cover for '%s' failed: %s", schedule["playlist_title"], e)
        detail["cover"] = f"failed: {e}"[:200]
    return result.get("tracks_added") or len(rating_keys), cost


def run_schedule(schedule_id: str) -> str:
    """Run a schedule the caller has claimed, and record the outcome: 'ok', 'error' or 'skipped'."""
    schedule = get_schedule(schedule_id)
    title = schedule["playlist_title"]
    fields: dict[str, Any] = {
        "running_since": None,
        "last_run_at": _now().isoformat(),
        "next_run_at": _next_slot(schedule),
        "last_error": None,
    }
    detail: dict[str, Any] = {}
    started = time.monotonic()
    try:
        track_count, cost = _refresh(schedule, detail)
        fields.update(last_status="ok", last_track_count=track_count, failures=0, cost_per_run=cost)
        logger.info("Scheduled refresh of '%s': %d tracks, $%.4f", title, track_count, cost)
    except ScheduleSkipped as e:
        cost = 0.0
        fields.update(last_status="skipped", last_error=str(e))
    except Exception as e:
        if not isinstance(e, ScheduleError):
            logger.exception("Scheduled refresh of '%s' failed", title)
        cost = getattr(e, "cost", 0.0)
        failures = schedule["failures"] + 1
        fields.update(last_status="error", last_error=str(e)[:500], failures=failures)
        if failures >= MAX_FAILURES and schedule["enabled"]:
            fields.update(enabled=0, paused_reason=f"Paused after {failures} failed runs in a row")
        logger.warning("Scheduled refresh of '%s' failed (%d in a row): %s", title, failures, e)
    fields["total_cost"] = schedule["total_cost"] + cost
    _write(schedule_id, fields)
    # Fork addition: one line per refresh, with what went into it and how it ended
    from backend import runlog

    runlog.write("refreshes", {"schedule_id": schedule_id, "schedule": title, "outcome": fields["last_status"],
                               "error": fields.get("last_error"), "cost": cost, "failures": fields.get("failures"),
                               "duration_s": round(time.monotonic() - started, 1), **detail})
    return fields["last_status"]


def clear_stale_runs() -> int:
    """Clear running_since markers left behind by a crash or SIGKILL so schedules resume cleanly on boot."""
    with _db() as conn:
        cur = conn.execute("UPDATE schedules SET running_since = NULL WHERE running_since IS NOT NULL")
        conn.commit()
        return cur.rowcount


def run_due() -> None:
    """Run every enabled schedule whose time has come, isolating errors per schedule."""
    if library_cache.get_sync_progress()["is_syncing"]:
        return  # Wait for the library; due schedules run at the next check
    with _db() as conn:
        due = conn.execute(
            "SELECT id FROM schedules WHERE enabled = 1 AND next_run_at <= ? ORDER BY next_run_at",
            (_now().isoformat(),),
        ).fetchall()
    for row in due:
        if claim(row["id"], only_if_due=True):
            try:
                run_schedule(row["id"])
            except Exception:
                logger.exception("Unexpected error in scheduled run %s", row["id"])
                try:
                    _write(row["id"], {"running_since": None})
                except Exception:
                    pass
