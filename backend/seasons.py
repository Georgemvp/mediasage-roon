"""Fork addition: let the date colour a playlist (season, holidays, the turn of the year).

December asks for different music than January, even for the same request. Every generation
(and every scheduled refresh, on the day it runs) gets a short description of the moment:
the date, the season and nearby occasions (Dutch calendar: Sinterklaas, Christmas, New Year's
Eve, carnival, Easter, King's Day, ...). How much it counts is the request's `seasonal` setting:

- "off":    the date is not mentioned;
- "subtle": the time of year colours the choice; at most a few seasonal tracks;
- "strong": lean in; holiday tracks are welcome (about a third) when they suit the request.

For "subtle" and "strong" the candidate pool also gets library tracks whose title or album names
the occasion (Christmas songs only end up in a pool by chance otherwise).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Iterable

SEASONAL_MODES = ("off", "subtle", "strong")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Extra pool tracks found by title/album keyword, per mode
KEYWORD_POOL = {"subtle": 40, "strong": 200}


@dataclass
class Moment:
    name: str                       # English, for the AI
    start: date
    end: date                       # inclusive
    day: date | None = None         # the day itself, for "in N days"
    keywords: list[str] = field(default_factory=list)
    vibe: str = ""

    def describe(self, today: date) -> str:
        if self.day is None:
            return self.name
        delta = (self.day - today).days
        if delta > 1:
            return f"{self.name} (in {delta} days)"
        if delta == 1:
            return f"{self.name} (tomorrow)"
        if delta == 0:
            return f"{self.name} (today)"
        return f"{self.name} (just past)"


def easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month = (h + m - 7 * n + 114) // 31
    return date(year, month, (h + m - 7 * n + 114) % 31 + 1)


CHRISTMAS_WORDS = ["christmas", "xmas", "kerst", "noel", "noël", "santa", "sleigh", "jingle", "mistletoe",
                   "holly", "holiday", "silent night", "white christmas", "navidad", "weihnacht"]
WINTER_WORDS = ["winter", "snow", "december", "frost", "fireplace", "sneeuw"]


def moments(year: int) -> list[Moment]:
    out = []
    for y in (year - 1, year, year + 1):   # windows that cross the turn of the year
        sint = date(y, 12, 5)
        out.append(Moment("Sinterklaas (Dutch St Nicholas' eve)", date(y, 11, 15), sint, sint,
                          ["sinterklaas", "sint nicolaas"], "playful, family, cosy"))
        xmas = date(y, 12, 25)
        out.append(Moment("Christmas", date(y, 12, 1), date(y, 12, 26), xmas, CHRISTMAS_WORDS,
                          "festive, warm, nostalgic, candlelit"))
        nye = date(y, 12, 31)
        out.append(Moment("New Year's Eve", date(y, 12, 27), date(y + 1, 1, 1), nye,
                          ["new year", "auld lang syne", "oud en nieuw", "happy new"],
                          "looking back, celebrating, the countdown"))
        out.append(Moment("the start of a new year", date(y, 1, 2), date(y, 1, 31), None,
                          ["new year", "january"], "fresh start, hopeful, clear-headed, a bit of January blues"))
        val = date(y, 2, 14)
        out.append(Moment("Valentine's Day", date(y, 2, 8), val, val, ["valentine"], "romantic"))
        e = easter(y)
        carnival = e - timedelta(days=49)   # carnival Sunday; Sat-Tue
        out.append(Moment("carnival (Dutch south)", carnival - timedelta(days=1), carnival + timedelta(days=2), carnival,
                          ["carnaval", "carnival"], "party, brass, sing-along"))
        out.append(Moment("Easter", e - timedelta(days=3), e + timedelta(days=1), e,
                          ["easter", "pasen", "resurrection"], "spring, light, renewal"))
        kings = date(y, 4, 27) if date(y, 4, 27).weekday() != 6 else date(y, 4, 26)
        out.append(Moment("King's Day (Dutch national party, orange)", kings - timedelta(days=1), kings, kings,
                          ["oranje", "orange"], "outdoor party, Dutch sing-along"))
        out.append(Moment("Liberation Day (Netherlands)", date(y, 5, 5), date(y, 5, 5), date(y, 5, 5),
                          ["freedom", "vrijheid", "liberation"], "freedom, festival"))
        out.append(Moment("the summer holidays", date(y, 7, 10), date(y, 8, 31), None,
                          ["summer", "zomer", "beach"], "carefree, sunny, travel"))
        hall = date(y, 10, 31)
        out.append(Moment("Halloween", date(y, 10, 25), hall, hall, ["halloween", "ghost", "witch", "spooky"],
                          "playfully dark"))
    return out


def season(day: date) -> tuple[str, str]:
    """(season, how it tends to feel) for the Netherlands; meteorological seasons (December is winter)."""
    if day.month in (12, 1, 2):
        return "winter", "dark early evenings, cold, indoor and cosy"
    if day.month in (3, 4, 5):
        return "spring", "lighter days, blossoming, fresh"
    if day.month in (6, 7, 8):
        return "summer", "long light evenings, warm, outdoors"
    return "autumn", "rain and wind, falling leaves, getting darker, mellow"


def current_moments(day: date) -> list[Moment]:
    return sorted((m for m in moments(day.year) if m.start <= day <= m.end),
                  key=lambda m: abs(((m.day or day) - day).days))


def context(day: date, mode: str) -> str:
    """The prompt text for the date, or "" when mode is off."""
    if mode not in ("subtle", "strong"):
        return ""
    name, feel = season(day)
    lines = [f"Date: {DAYS[day.weekday()]} {day.day} {day.strftime('%B')} {day.year}: {name} in the Netherlands "
             f"({feel})."]
    now = current_moments(day)
    if now:
        lines.append("Around now: " + "; ".join(f"{m.describe(day)} - {m.vibe}" for m in now) + ".")
    if mode == "subtle":
        lines.append("Let the time of year colour the selection subtly where it fits the request. Do not turn it into a "
                     "holiday playlist: at most two or three clearly seasonal tracks, and only if they suit the request.")
    else:
        lines.append("Lean into the time of year: seasonal and holiday tracks from the library are welcome (up to about "
                     "a third of the playlist) as long as they suit the mood of the request.")
    return " ".join(lines)


def describe_nl(day: date) -> dict[str, Any]:
    """For MacStatus: what the date means right now (Dutch labels)."""
    names = {"winter": "winter", "spring": "lente", "summer": "zomer", "autumn": "herfst"}
    return {
        "datum": day.isoformat(),
        "seizoen": names[season(day)[0]],
        "momenten": [m.describe(day) for m in current_moments(day)],
    }


def keywords(day: date) -> list[str]:
    words: list[str] = []
    for m in current_moments(day):
        words += m.keywords
    if season(day)[0] == "winter":
        words += WINTER_WORDS
    return list(dict.fromkeys(w.lower() for w in words))


def keyword_tracks(pool: Iterable[Any], day: date, mode: str, rng: random.Random | None = None) -> list[Any]:
    """Pool tracks whose title or album names the moment (word-boundary matched), sampled."""
    limit = KEYWORD_POOL.get(mode, 0)
    words = keywords(day)
    if not limit or not words:
        return []
    import re

    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    hits = [t for t in pool if pattern.search(f"{t.title} {t.album}")]
    rng = rng or random.Random()
    return rng.sample(hits, min(limit, len(hits)))


def today() -> date:
    """Local date (the container runs with TZ=Europe/Amsterdam)."""
    return datetime.now().date()
