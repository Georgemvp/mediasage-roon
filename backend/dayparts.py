"""Fork addition: a playlist for every part of every day, refreshed weekly ("context-aware").

Friday evening asks for different music than Saturday morning or Sunday afternoon. A request can
name the moment it is for (`moment_weekday` 0=Monday..6, `moment_daypart`); the generator then tells
the AI what that moment is like, and the date context (seasons.py) uses that day.

`setup()` creates the standard set in the background: one playlist per chosen day x daypart, each
with a weekly schedule that runs an hour before its daypart starts, so it is fresh when you play it
and the season/holiday context is that of the day itself.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date, timedelta
from typing import Any

logger = logging.getLogger(__name__)

# name: (start hour, end hour, English label)
DAYPARTS: dict[str, tuple[int, int, str]] = {
    "ochtend": (6, 12, "morning"),
    "middag": (12, 18, "afternoon"),
    "avond": (18, 24, "evening"),
    "nacht": (0, 6, "night"),
}
DAY_NL = ["maandag", "dinsdag", "woensdag", "donderdag", "vrijdag", "zaterdag", "zondag"]
DAY_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TITLE_SUFFIX = " (dagdeel)"

# What a moment tends to be like in a Dutch week; (weekday or kind, daypart) -> vibe
_VIBES: dict[tuple[str, str], str] = {
    ("monday", "ochtend"): "Monday morning: easing into the week, coffee, gentle but motivating",
    ("weekday", "ochtend"): "a weekday morning: waking up, breakfast and commute, getting going, positive energy",
    ("weekday", "middag"): "a weekday afternoon: working and focusing, steady unobtrusive energy, beating the afternoon dip",
    ("weekday", "avond"): "a weekday evening: home from work, cooking and dinner, unwinding",
    ("weekday", "nacht"): "a weeknight late: winding down before sleep, quiet and soft",
    ("friday", "middag"): "Friday afternoon: the week is almost over, lighter and more upbeat",
    ("friday", "avond"): "Friday evening: the weekend starts, drinks and dinner with friends, festive and upbeat",
    ("friday", "nacht"): "Friday night late: after the drinks, late-night grooves, still a bit of a party",
    ("saturday", "ochtend"): "Saturday morning: sleeping in, slow coffee, the newspaper, lazy and sunny",
    ("saturday", "middag"): "Saturday afternoon: errands, the market, chores with good music, outdoors, upbeat but relaxed",
    ("saturday", "avond"): "Saturday evening: going out or friends over, the most energetic evening of the week",
    ("saturday", "nacht"): "Saturday night late: dancing on or the after-party wind-down, nocturnal",
    ("sunday", "ochtend"): "Sunday morning: calm and unhurried, brunch, acoustic and soulful",
    ("sunday", "middag"): "Sunday afternoon: mellow, a walk, reading on the couch, lounge",
    ("sunday", "avond"): "Sunday evening: winding down the weekend, reflective, getting ready for Monday",
    ("sunday", "nacht"): "Sunday night: quiet and introspective, soft and sleepy",
}


def _kind(weekday: int) -> str:
    return {0: "monday", 4: "friday", 5: "saturday", 6: "sunday"}.get(weekday, "weekday")


def vibe(weekday: int, daypart: str) -> str:
    kind = _kind(weekday)
    return _VIBES.get((kind, daypart)) or _VIBES[("weekday", daypart)]


def title(weekday: int, daypart: str) -> str:
    """'Vrijdagavond (dagdeel)'."""
    return f"{DAY_NL[weekday].capitalize()}{daypart}{TITLE_SUFFIX}"


def label_nl(weekday: int, daypart: str) -> str:
    return f"{DAY_NL[weekday]}{daypart}"


def context(weekday: int | None, daypart: str | None) -> str:
    """Prompt text for the moment a playlist is for, or ""."""
    if weekday is None or daypart not in DAYPARTS:
        return ""
    start, end, en = DAYPARTS[daypart]
    return (f"This playlist is for {DAY_EN[weekday]} {en} ({start:02d}:00-{end:02d}:00): {vibe(weekday, daypart)}. "
            "Choose music that fits that moment as well as the request.")


def target_day(today: date, weekday: int | None) -> date:
    """The next date (today or later) that falls on weekday, for the season context."""
    if weekday is None:
        return today
    return today + timedelta(days=(weekday - today.weekday()) % 7)


def run_slot(weekday: int, daypart: str) -> tuple[int, int]:
    """(weekday, hour) for the weekly refresh: an hour before the daypart starts (night: 23:00 that day)."""
    start = DAYPARTS[daypart][0]
    if start == 0:
        return weekday, 23
    return weekday, start - 1


def prompt_for(weekday: int, daypart: str, taste: str = "") -> str:
    """The (Dutch) prompt stored with the playlist; the moment fields carry the English context."""
    base = f"Muziek voor {label_nl(weekday, daypart)}."
    return f"{base} {taste.strip()}".strip() if taste.strip() else base


# =============================================================================
# Creating the standard set
# =============================================================================

_lock = threading.Lock()
_state: dict[str, Any] = {"running": False, "done": 0, "total": 0, "current": None, "errors": [],
                          "created": [], "skipped": [], "finished_at": None, "cost": 0.0}


def state() -> dict[str, Any]:
    return json.loads(json.dumps(_state))


def existing_moments() -> dict[tuple[int, str], dict[str, Any]]:
    from backend import scheduler

    out = {}
    for s in scheduler.list_schedules():
        req = s["request"]
        if req.get("moment_weekday") is not None and req.get("moment_daypart"):
            out[(int(req["moment_weekday"]), req["moment_daypart"])] = s
    return out


def _generate(request: dict[str, Any]) -> tuple[list[str], str, float]:
    from backend.generator import generate_playlist_stream

    keys: list[str] = []
    complete: dict[str, Any] | None = None
    for chunk in generate_playlist_stream(**request, save_to_history=False):
        event, _, data = chunk.partition("\ndata: ")
        if not data:
            continue
        event, payload = event.removeprefix("event: "), json.loads(data)
        if event == "error":
            raise RuntimeError(payload.get("message") or "generation failed")
        if event == "tracks":
            keys += [t["rating_key"] for t in payload["batch"]]
        elif event == "complete":
            complete = payload
    if not complete or not keys:
        raise RuntimeError("generation ended without tracks")
    return keys, complete.get("narrative") or "", complete.get("estimated_cost") or 0.0


def _create_one(weekday: int, daypart: str, options: dict[str, Any]) -> float:
    from backend import scheduler
    from backend.config import get_current_media_client
    from backend.models import GenerateRequest

    media_client = get_current_media_client()
    if not media_client or not media_client.is_connected():
        raise RuntimeError("media server not connected")
    request = GenerateRequest(
        prompt=prompt_for(weekday, daypart, options.get("taste", "")),
        genres=options.get("genres") or [], decades=options.get("decades") or [],
        exclude_artists=options.get("exclude_artists") or [],
        track_count=options.get("track_count", 25), seasonal=options.get("seasonal", "subtle"),
        max_tracks_to_ai=options.get("max_tracks_to_ai", 2000), min_rating=options.get("min_rating", 0),
        moment_weekday=weekday, moment_daypart=daypart,
    ).model_dump(exclude={"seed_track", "additional_notes"})
    keys, narrative, cost = _generate(request)
    name = title(weekday, daypart)
    saved = media_client.create_playlist(name, keys, narrative)
    if not saved.get("success"):
        raise RuntimeError(saved.get("error") or "saving the playlist failed")
    day, hour = run_slot(weekday, daypart)
    scheduler.create_schedule(
        playlist_id=str(saved["playlist_id"]), playlist_title=name, server_id=media_client.get_machine_identifier(),
        request=request, frequency="weekly", hour=hour, weekday=day, tz_name=options.get("timezone", "Europe/Amsterdam"),
        cost_per_run=cost,
    )
    return cost


def setup(days: list[int], parts: list[str], options: dict[str, Any]) -> bool:
    """Create the missing playlists of days x parts in a background thread. False if one is running."""
    days = sorted({int(d) for d in days if 0 <= int(d) <= 6})
    parts = [p for p in DAYPARTS if p in set(parts)]
    if not days or not parts:
        raise ValueError("choose at least one day and one daypart")
    if not _lock.acquire(blocking=False):
        return False
    have = existing_moments()
    todo = [(d, p) for d in days for p in parts if (d, p) not in have]
    _state.update(running=True, done=0, total=len(todo), current=None, errors=[], created=[], cost=0.0,
                  skipped=[label_nl(d, p) for d in days for p in parts if (d, p) in have], finished_at=None)

    def work():
        try:
            for weekday, daypart in todo:
                _state["current"] = label_nl(weekday, daypart)
                try:
                    _state["cost"] += _create_one(weekday, daypart, options)
                    _state["created"].append(label_nl(weekday, daypart))
                except Exception as e:
                    logger.exception("Daypart playlist %s failed", label_nl(weekday, daypart))
                    _state["errors"].append(f"{label_nl(weekday, daypart)}: {e}"[:200])
                _state["done"] += 1
        finally:
            _state.update(running=False, current=None, finished_at=time.time())
            _lock.release()

    threading.Thread(target=work, name="daypart-setup", daemon=True).start()
    return True
