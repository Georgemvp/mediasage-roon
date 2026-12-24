"""Fork addition: the weather forecast for when a playlist will be played (Open-Meteo, no API key).

A grey, rainy Sunday afternoon asks for different music than a sunny one. The generator adds one
line about the expected weather for the playlist's moment (its daypart on its day, or the coming
six hours when it has none). Location: WEATHER_LAT / WEATHER_LON, default De Bilt (the middle of the
Netherlands, the KNMI station) so no personal location leaves the machine. WEATHER=off disables it.
Forecasts are cached for 30 minutes; failures just mean no weather line.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.parse
import urllib.request
from datetime import date, datetime
from typing import Any

from backend.config import local_tz

logger = logging.getLogger(__name__)

URL = ("https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
       "&hourly=temperature_2m,precipitation,weather_code,cloud_cover,wind_speed_10m"
       "&timezone={tz}&forecast_days=8")
CACHE_S = 1800

# WMO weather codes -> (English, Dutch)
_CODES = [
    ((0,), "clear sky", "zonnig"),
    ((1, 2), "partly cloudy", "half bewolkt"),
    ((3,), "overcast", "bewolkt"),
    ((45, 48), "foggy", "mistig"),
    ((51, 53, 55, 56, 57), "drizzle", "motregen"),
    ((61, 63, 80, 81), "rain", "regen"),
    ((65, 82), "heavy rain", "zware regen"),
    ((66, 67), "freezing rain", "ijzel"),
    ((71, 73, 75, 77, 85, 86), "snow", "sneeuw"),
    ((95, 96, 99), "thunderstorms", "onweer"),
]
_cache: dict[str, Any] = {"t": 0.0, "data": None}
_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get("WEATHER", "on").lower() not in ("off", "0", "false", "no")


def _location() -> tuple[float, float]:
    try:
        return float(os.environ.get("WEATHER_LAT", "52.10")), float(os.environ.get("WEATHER_LON", "5.18"))
    except ValueError:
        return 52.10, 5.18


def _fetch() -> dict[str, Any] | None:
    with _lock:
        if _cache["data"] and time.time() - _cache["t"] < CACHE_S:
            return _cache["data"]
    lat, lon = _location()
    tz_param = urllib.parse.quote(str(local_tz()), safe="")
    try:
        with urllib.request.urlopen(URL.format(lat=lat, lon=lon, tz=tz_param), timeout=10) as r:
            data = json.load(r)["hourly"]
    except Exception as e:
        logger.warning("Weather forecast unavailable: %s", e)
        return None
    with _lock:
        _cache.update(t=time.time(), data=data)
    return data


def describe_code(code: int) -> tuple[str, str]:
    for codes, en, nl in _CODES:
        if code in codes:
            return en, nl
    return "mixed weather", "wisselvallig"


def summarize(hourly: dict[str, Any], day: date, start: int, end: int) -> dict[str, Any] | None:
    """Average/most telling weather for hours [start, end) on day."""
    idx = [i for i, t in enumerate(hourly.get("time", []))
           if t[:10] == day.isoformat() and start <= int(t[11:13]) < end]
    if not idx:
        return None

    def vals(key):
        return [hourly[key][i] for i in idx if hourly.get(key) and hourly[key][i] is not None]

    temps, rain, wind, cloud = vals("temperature_2m"), vals("precipitation"), vals("wind_speed_10m"), vals("cloud_cover")
    codes = vals("weather_code")
    # The most significant weather of the period (WMO codes grow with severity)
    code = max(codes) if codes else 0
    if codes and sum(1 for c in codes if c >= 51) < len(codes) / 3:
        code = max((c for c in codes if c < 51), default=code)   # a passing shower doesn't make it a rainy evening
    en, nl = describe_code(int(code))
    return {
        "temp": round(sum(temps) / len(temps)) if temps else None,
        "rain_mm": round(sum(rain), 1) if rain else 0.0,
        "wind_kmh": round(max(wind)) if wind else None,
        "cloud": round(sum(cloud) / len(cloud)) if cloud else None,
        "en": en, "nl": nl,
    }


def _text(w: dict[str, Any], when: str) -> str:
    bits = [w["en"]]
    if w["temp"] is not None:
        bits.append(f"{w['temp']}°C")
    if w["rain_mm"] >= 1:
        bits.append(f"{w['rain_mm']} mm rain")
    if w["wind_kmh"] and w["wind_kmh"] >= 30:
        bits.append("windy" if w["wind_kmh"] < 50 else "stormy")
    return (f"Weather forecast for {when}: {', '.join(bits)}. Let it colour the mood a little "
            "(e.g. cosy for rain and cold, brighter for sun) where it fits the request.")


def for_moment(day: date, start: int, end: int, when: str) -> tuple[str, dict[str, Any] | None]:
    """(prompt line, summary) for a period, or ("", None)."""
    if not enabled():
        return "", None
    hourly = _fetch()
    if not hourly:
        return "", None
    w = summarize(hourly, day, start, end)
    return (_text(w, when), w) if w else ("", None)


def for_now(now: datetime | None = None) -> tuple[str, dict[str, Any] | None]:
    """The coming hours (a playlist made to play right away)."""
    now = now or datetime.now(local_tz())
    start = now.hour
    end = min(24, start + 6)
    return for_moment(now.date(), start, end, "the next few hours")
