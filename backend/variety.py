"""Fork addition: variety across playlists, and the right version of a song.

- One song, one candidate: of the versions in the pool (remaster, edit, hi-res copy, compilation) the album original
  is kept, and it shows the song's earliest year.
- What today's other playlists already played stays out: by song, not by file, so another version of the same
  song does not slip through.
- Artists that already had a turn today count a little less, so favourites do not show up in every playlist.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from backend.audio import norm_title, primary_artist

# Words in a title's decoration (brackets, " - ...") or an album name that mark a version other than the original
_VERSION = re.compile(
    r"\b(?:edit(?:ed)?|radio|single version|mono|re-?mix(?:ed)?|mix|demo|instrumental|karaoke|khz|\d+ ?bit|"
    r"score|re-?recorded|alternate|alt\.|take|session|rehearsal|version|acoustic|unplugged|extended|dub|"
    r"a cappella|reprise)\b", re.I)
_REMASTER = re.compile(r"\bre-?master", re.I)
_COMPILATION = re.compile(
    r"^best\b|\b(?:greatest hits|best of|the very best|collection|essential|anthology|hits|gold|ultimate|singles|"
    r"introduction to|definitive|platinum|number ones|no\. 1s|love songs|ballads|soundtrack|compilation)\b", re.I)
_DECORATION = re.compile(r"[(\[{]([^)\]}]*)[)\]}]|\s-\s(.*)$")

ARTIST_PENALTY = 0.6      # per earlier playlist the artist was in (in the last ARTIST_DAYS days)
ARTIST_PENALTY_MAX = 2.0
ARTIST_DAYS = 4
ARTIST_OLDER = 0.5        # a playlist older than RECENT_HOURS weighs half
LONG_TITLE_WORDS = 3      # a title this long is the same song whoever is credited ("Just the Two of Us")


def song_key(artist: str, title: str) -> tuple[str, str]:
    return primary_artist(artist), norm_title(title)


def _decoration(title: str) -> str:
    return " ".join(a or b or "" for a, b in _DECORATION.findall(title or ""))


_ORIGINAL = re.compile(r"\b(?:album|lp|original|studio) version\b", re.I)


def version_cost(track: Any) -> float:
    """Lower is closer to the original album version."""
    deco = _ORIGINAL.sub("", _decoration(track.title))
    cost = 0.0
    if _VERSION.search(deco):
        cost += 2.0
    elif _REMASTER.search(deco):
        cost += 0.3
    if _COMPILATION.search(track.album or ""):
        cost += 1.0
    if _VERSION.search(track.album or "") and not _COMPILATION.search(track.album or ""):
        cost += 0.5          # "Unplugged", "Mono Version" albums
    return cost + (track.year or 3000) / 10000


def best_versions(pool: list[Any], scores: dict[str, float]) -> tuple[list[Any], int]:
    """Keep one version per song; it inherits the best score and the earliest year of its group.

    Returns (pool, number of versions dropped)."""
    groups: dict[tuple[str, str], list[Any]] = {}
    for t in pool:
        groups.setdefault(song_key(t.artist, t.title), []).append(t)
    kept: list[Any] = []
    for versions in groups.values():
        if len(versions) == 1:
            kept.append(versions[0])
            continue
        best = min(versions, key=version_cost)
        top = max(scores.get(v.rating_key, 0.0) for v in versions)
        if top:
            scores[best.rating_key] = top
        rating = max((v.user_rating or 0) for v in versions)
        if rating and (best.user_rating or 0) < rating:
            best.user_rating = rating
        years = [v.year for v in versions if v.year]
        if years:
            best.year = min(years)
        kept.append(best)
    return kept, len(pool) - len(kept)


def recently_played_songs(recent: list[dict]) -> tuple[set[tuple[str, str]], set[str]]:
    """(song keys, long titles) of tracks other playlists got recently."""
    songs, titles = set(), set()
    for t in recent:
        artist, title = t.get("artist") or "", t.get("title") or ""
        key = song_key(artist, title)
        songs.add(key)
        if len(re.sub(r"[(\[{].*?[)\]}]", "", title).split()) >= LONG_TITLE_WORDS:
            titles.add(key[1])
    return songs, titles


def recent_song_keys(pool: list[Any], recent: list[dict]) -> set[str]:
    """Rating keys in the pool that are a song from `recent`, in any version."""
    songs, titles = recently_played_songs(recent)
    out = set()
    for t in pool:
        key = song_key(t.artist, t.title)
        if key in songs or key[1] in titles:
            out.add(t.rating_key)
    return out


MEMORY_DAYS = 14          # a playlist does not repeat its own songs for this long, when there is enough else


def songs_to_skip(pool: list[Any], recent: list[dict], schedule_id: str | None, avoid: set[str], needed: int,
                  fresh_hours: float = 36) -> set[str]:
    """Songs not to offer again: what this same playlist (or, without a schedule, any earlier request) had in the
    last MEMORY_DAYS, and what every playlist had in the last hours; for a schedule every playlist counts for
    MEMORY_DAYS. In a pool too small for that a shorter memory, or none."""
    today = [t for t in recent if (t.get("hours_ago") or 0) <= fresh_hours]
    own = [t for t in recent if t.get("schedule_id") == schedule_id]
    # A schedule leaves out what ANY playlist had in those days: with several mixes a day the same song otherwise
    # came back in the next one after 36 hours. A request someone types may use songs from mixes nobody played.
    steps = ([recent] if schedule_id else []) + [today + own, today]
    for songs in steps:
        skip = recent_song_keys(pool, songs) - avoid
        if len(pool) - len(avoid) - len(skip) >= needed:
            return skip
    return set()


def artist_penalties(pool: list[Any], recent: list[dict], fresh_hours: float = 36) -> dict[str, float]:
    """Score penalty per rating key for artists recent playlists already used (counted per playlist; one older
    than `fresh_hours` weighs half). It outweighs the habit bonus once an artist has just had a turn, so the
    same favourites do not come back every daypart."""
    per_run: Counter = Counter()
    seen: dict[tuple[Any, str], float] = {}
    for t in recent:
        key = (t.get("run"), primary_artist(t.get("artist") or ""))
        seen[key] = min(seen.get(key, 1e9), t.get("hours_ago") or 0.0)
    for (_, artist), hours in seen.items():
        per_run[artist] += 1.0 if hours <= fresh_hours else ARTIST_OLDER
    out = {}
    for t in pool:
        n = per_run.get(primary_artist(t.artist), 0)
        if n:
            out[t.rating_key] = -min(ARTIST_PENALTY_MAX, ARTIST_PENALTY * n)
    return out
