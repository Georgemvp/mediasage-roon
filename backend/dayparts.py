"""Fork addition: context-aware playlists per daypart ("Dagdeelmix").

Friday evening asks for different music than Saturday morning or Sunday afternoon. A request can
name the moment it is for (`moment_weekday` 0=Monday..6, `moment_daypart`), or `moment_auto` for the
coming daypart at generation time; the generator then tells the AI what that moment is like, and the
date and weather context use that moment.

`create_rolling()` makes ONE playlist with a "dayparts" schedule: it is refilled an hour before every
daypart (05, 11, 17, 23 o'clock), so Roon and Plex show a single playlist that always fits the moment.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date, datetime, timedelta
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
DEFAULT_TITLE = "Dagdeelmix"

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


def at(moment: datetime) -> tuple[int, str]:
    """(weekday, daypart) at a time. Night hours belong to the evening before: Saturday 02:00 is Friday night."""
    for name, (start, end, _) in DAYPARTS.items():
        if start <= moment.hour < end:
            weekday = moment.weekday()
            if start == 0:
                weekday = (weekday - 1) % 7
            return weekday, name
    raise AssertionError("dayparts cover the whole day")


def coming(now: datetime | None = None) -> tuple[int, str]:
    """The daypart a playlist made now is for: the one starting within the next 90 minutes, else the current one.

    Scheduled runs are an hour before a daypart (05, 11, 17, 23), so they fill the playlist for the next one.
    """
    from backend.config import local_tz

    return at((now or datetime.now(local_tz())) + timedelta(minutes=90))


def prompt_for(taste: str = "") -> str:
    """The (Dutch) prompt stored with the rolling playlist; the moment is added at each run."""
    base = "Muziek die past bij het dagdeel: de dag, het tijdstip, het seizoen en het weer."
    return f"{base} {taste.strip()}".strip() if taste.strip() else base


# =============================================================================
# Creating the rolling playlist
# =============================================================================

_lock = threading.Lock()
_state: dict[str, Any] = {"running": False, "error": None, "title": None, "finished_at": None}


def state() -> dict[str, Any]:
    return dict(_state)


def rolling_schedules() -> list[dict[str, Any]]:
    from backend import scheduler

    return [s for s in scheduler.list_schedules() if s["request"].get("moment_auto")]


def _generate(request: dict[str, Any]) -> tuple[list[str], str, float, str]:
    from backend.generator import generate_playlist_stream

    keys: list[str] = []
    complete: dict[str, Any] | None = None
    params = {k: v for k, v in request.items() if k not in ("moment_title",)}
    for chunk in generate_playlist_stream(**params, save_to_history=False):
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
    narrative = complete.get("narrative") or ""
    if complete.get("moment_label"):
        narrative = f"{complete['moment_label']} · {narrative}"
    return keys, narrative, complete.get("estimated_cost") or 0.0, complete.get("moment_label") or ""


def _create(options: dict[str, Any]) -> None:
    from backend import scheduler
    from backend.config import get_current_media_client
    from backend.models import GenerateRequest

    media_client = get_current_media_client()
    if not media_client or not media_client.is_connected():
        raise RuntimeError("media server not connected")
    request = GenerateRequest(
        prompt=prompt_for(options.get("taste", "")),
        genres=options.get("genres") or [], decades=options.get("decades") or [],
        exclude_artists=options.get("exclude_artists") or [],
        track_count=options.get("track_count", 25), seasonal=options.get("seasonal", "subtle"),
        max_tracks_to_ai=options.get("max_tracks_to_ai", 2000), min_rating=options.get("min_rating", 0),
        moment_auto=True,
    ).model_dump(exclude={"seed_track", "additional_notes"})
    keys, narrative, cost, label = _generate(request)
    name = (options.get("title") or DEFAULT_TITLE).strip()
    if label and request.get("moment_title", True):
        name = f"{name} · {label}"
    saved = media_client.create_playlist(name, keys, narrative)
    if not saved.get("success"):
        raise RuntimeError(saved.get("error") or "saving the playlist failed")
    try:
        from backend import covers

        base = (options.get("title") or DEFAULT_TITLE).strip()
        covers.update(media_client, str(saved.get("playlist_id")), keys, label or base, base if label else "")
    except Exception as e:
        logger.warning("Cover for the daypart playlist failed: %s", e)
    scheduler.create_schedule(
        playlist_id=str(saved["playlist_id"]), playlist_title=name, server_id=media_client.get_machine_identifier(),
        request=request, frequency="dayparts", hour=0, weekday=0,
        tz_name=options.get("timezone", "Europe/Amsterdam"), cost_per_run=cost,
    )


def create_rolling(options: dict[str, Any]) -> bool:
    """Make the rolling daypart playlist in the background. False if one is being made."""
    if not _lock.acquire(blocking=False):
        return False
    _state.update(running=True, error=None, title=options.get("title") or DEFAULT_TITLE, finished_at=None)

    def work():
        try:
            _create(options)
        except Exception as e:
            logger.exception("Creating the daypart playlist failed")
            _state["error"] = str(e)[:300]
        finally:
            _state.update(running=False, finished_at=time.time())
            _lock.release()

    threading.Thread(target=work, name="daypart-playlist", daemon=True).start()
    return True


