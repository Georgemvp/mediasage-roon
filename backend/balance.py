"""Fork addition: how much of a playlist should be familiar or new, and who the listener is, from what they play.

Every track falls in one of three groups: a song you heard before, a new song by an artist you know, or an artist
that is new to you. The starting point for the share of each is your own listening of the last months. It then
corrects itself: when you listen to a MediaSage playlist, each group gets a tally of tracks heard and tracks
skipped, and a group you keep skipping shrinks while one you sit through grows. The shares are drawn from what is
known so far (Thompson sampling), so with little evidence it keeps trying things and with more it settles.

A playlist nobody started says nothing: it does not count as skipped.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections import Counter
from collections.abc import Iterable
from typing import Any

from backend import library_cache, listening, runlog, variety

logger = logging.getLogger(__name__)

HEARD, ARTIST, NEW = "heard", "artist", "new"
GROUPS = (HEARD, ARTIST, NEW)
LABELS = {HEARD: "heard before", ARTIST: "new song, known artist", NEW: "new artist"}
KNOWN_ARTIST = 3          # heard this often: you know the artist
MIX_DAYS = 90             # your own mix is taken from this many days
MIX_MIN = 100             # fewer listens than this: DEFAULT instead
DEFAULT = {HEARD: 0.35, ARTIST: 0.45, NEW: 0.20}
HEARD_MAX = 0.40          # a playlist is there to bring something: at most this much heard before
FLOOR = 0.12              # every group keeps a place, or it could never prove itself again
PRIOR = 10                # tracks' worth of "no difference between the groups" to start from
MIN_HEARD = 3             # a playlist with fewer tracks heard was not really listened to
PROFILE_DAYS = 60
FIND_PLAYS = 3            # a song first heard in PROFILE_DAYS and played this often since is a find that stuck

_cache: dict[str, Any] = {}
_lock = threading.Lock()


def _history() -> dict[str, Any]:
    """Songs and artists ever heard, and your own mix; recomputed when there are new listens."""
    stamp = (str(library_cache.DB_PATH), _count(), int(time.time() // 86400))
    with _lock:
        if _cache.get("stamp") == stamp:
            return _cache["data"]
    since = time.time() - MIX_DAYS * 86400
    songs: set[tuple[str, str]] = set()
    artists: Counter = Counter()
    mix: Counter = Counter()
    for ts, _, artist, title in listening.history():
        song = variety.song_key(artist or "", title or "")
        if ts >= since:
            mix[_group(song, songs, artists)] += 1
        songs.add(song)
        artists[song[0]] += 1
    data = {"songs": songs, "artists": artists, "mix": mix}
    with _lock:
        _cache.update(stamp=stamp, data=data)
    return data


def _count() -> tuple:
    conn = listening._conn()
    try:
        newest = conn.execute("SELECT COUNT(*), MAX(listened_at) FROM listens").fetchone()
        try:
            roon = conn.execute("SELECT COUNT(*) FROM roon_plays").fetchone()[0]
        except Exception:  # Roon control is off: no such table
            roon = 0
        return (*newest, roon)
    finally:
        conn.close()


def _group(song: tuple[str, str], songs: set, artists: Counter) -> str:
    return HEARD if song in songs else ARTIST if artists.get(song[0], 0) >= KNOWN_ARTIST else NEW


def groups(tracks: Iterable[Any]) -> dict[str, str]:
    """rating_key -> group. Empty without a listening history (then everything would seem new)."""
    data = _history()
    if len(data["songs"]) < MIX_MIN:
        return {}
    return {t.rating_key: _group(variety.song_key(t.artist or "", t.title or ""), data["songs"], data["artists"])
            for t in tracks}


def describe(keys: list[str]) -> dict[str, dict[str, Any]]:
    """rating_key -> its group, its place in your taste (0 furthest to 1 closest) and whether you gave it a heart.
    What is not known is left out, so an app can show what there is."""
    from types import SimpleNamespace

    from backend import taste

    rows = library_cache.get_tracks_by_keys(keys)
    group = groups([SimpleNamespace(rating_key=r["rating_key"], artist=r["artist"], title=r["title"]) for r in rows])
    try:
        places = taste.ranks()[0]
    except Exception as e:
        logger.warning("Place in the taste unavailable: %s", e)
        places = {}
    ratings = library_cache.user_ratings([r["rating_key"] for r in rows])
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = r["rating_key"]
        out[key] = {"favourite": (ratings.get(key) or 0) >= 8}
        if key in group:
            out[key]["group"] = group[key]
        if key in places:
            out[key]["taste"] = round(places[key], 2)
    return out


def own_mix() -> dict[str, float]:
    mix = _history()["mix"]
    total = sum(mix.values())
    return {g: mix[g] / total for g in GROUPS} if total >= MIX_MIN else dict(DEFAULT)


def outcomes(limit: int = 400) -> dict[str, dict[str, int]]:
    """Per group: tracks heard and skipped in MediaSage playlists that were really listened to."""
    reports = [f for f in runlog.read("feedback", limit=limit)
               if f.get("run_id") and (f.get("heard") or 0) >= MIN_HEARD]
    out = {g: {"heard": 0, "skipped": 0} for g in GROUPS}
    if not reports:
        return out
    wanted = {f["run_id"] for f in reports}
    made = {r["run_id"]: {t.get("rating_key"): t.get("group") for t in r.get("tracks") or []}
            for r in runlog.read("runs", limit=1000) if r.get("run_id") in wanted}
    for f in reports:
        group_of = made.get(f["run_id"], {})
        skipped = set(f.get("skipped_keys") or [])
        for key in skipped | set(f.get("heard_keys") or []):
            if group_of.get(key) in out:
                out[group_of[key]]["skipped" if key in skipped else "heard"] += 1
    return out


def shares(rng: random.Random | None = None, results: dict[str, dict[str, int]] | None = None) -> dict[str, float]:
    """The share of each group in the next playlist (sums to 1)."""
    rng = rng or random.Random()
    base = own_mix()
    if base[HEARD] > HEARD_MAX:      # hand the surplus to the other two, in proportion
        spare, rest = base[HEARD] - HEARD_MAX, (base[ARTIST] + base[NEW]) or 1.0
        base = {HEARD: HEARD_MAX, ARTIST: base[ARTIST] + spare * base[ARTIST] / rest,
                NEW: base[NEW] + spare * base[NEW] / rest}
    results = results if results is not None else outcomes()
    heard = sum(r["heard"] for r in results.values())
    skipped = sum(r["skipped"] for r in results.values())
    usual = (heard + 8.0) / (heard + skipped + 10.0)      # how often a track is sat through, whatever its group
    drawn = {g: rng.betavariate(results[g]["heard"] + PRIOR * usual, results[g]["skipped"] + PRIOR * (1 - usual))
             for g in GROUPS}
    raw = {g: base[g] * min(1.6, max(0.4, drawn[g] / usual)) for g in GROUPS}
    raw[HEARD] = min(raw[HEARD], HEARD_MAX / (1 - HEARD_MAX) * (raw[ARTIST] + raw[NEW]))
    total = sum(raw.values()) or 1.0
    out = {g: max(FLOOR, raw[g] / total) for g in GROUPS}
    over = sum(out.values()) - 1.0
    room = sum(v - FLOOR for v in out.values()) or 1.0
    return {g: v - over * (v - FLOOR) / room for g, v in out.items()}


def quotas(count: int, share: dict[str, float]) -> dict[str, int]:
    """Whole tracks per group, adding up to `count` (largest remainders first)."""
    exact = {g: share[g] * count for g in GROUPS}
    out = {g: math.floor(v) for g, v in exact.items()}
    for g in sorted(GROUPS, key=lambda g: out[g] - exact[g])[:count - sum(out.values())]:
        out[g] += 1
    return out


# =============================================================================
# Who the listener is, in words, for the AI
# =============================================================================


def _names(counter: Counter, names: dict[str, str], n: int, least: int = 3, leave_out: Iterable[str] = ()) -> list[str]:
    skip = set(leave_out)
    return [names[a] for a, c in counter.most_common(n + len(skip)) if c >= least and a not in skip][:n]


def artist_albums(names: Iterable[str], days: int = 730) -> dict[str, str]:
    """Artist -> rating key of their album you played most, for the artwork."""
    from backend import audio

    wanted = {audio.primary_artist(n): n for n in names}
    plays: dict[str, Counter] = {}
    for _, rk, artist, _ in listening.history(int(time.time()) - days * 86400):
        a = audio.primary_artist(artist or "")
        if rk and a in wanted:
            plays.setdefault(a, Counter())[rk] += 1
    rows = library_cache.get_tracks_by_keys([rk for c in plays.values() for rk, _ in c.most_common(20)])
    album = {r["rating_key"]: r.get("parent_rating_key") for r in rows}
    out: dict[str, str] = {}
    for a, c in plays.items():
        per: Counter = Counter()
        for rk, n in c.items():
            if album.get(rk):
                per[album[rk]] += n
        if per:
            out[wanted[a]] = per.most_common(1)[0][0]
    return out


def profile(now: float | None = None) -> dict[str, list[str]]:
    """Artists on repeat, long-time favourites, finds that stuck, genres played above average, artists skipped."""
    from backend import audio

    now = now or time.time()
    lately, years = Counter(), Counter()
    first: dict[tuple[str, str], float] = {}
    since: Counter = Counter()
    names: dict[str, str] = {}
    titles: dict[tuple[str, str], str] = {}
    keys: Counter = Counter()
    for ts, rk, artist, title in listening.history(0, int(now)):
        if not artist:
            continue
        song = variety.song_key(artist, title or "")
        a = song[0]
        if a not in names or len(artist) < len(names[a]):
            names[a] = artist             # "Dire Straits" rather than "Dire Straits & Friends"
        first.setdefault(song, ts)
        if ts >= now - 730 * 86400:
            years[a] += 1
        if ts >= now - 180 * 86400 and rk:
            keys[rk] += 1
        if ts >= now - PROFILE_DAYS * 86400:
            lately[a] += 1
            since[song] += 1
            titles[song] = title
    various = audio.primary_artist("Various Artists")
    top = [a for a, c in lately.most_common(9) if c >= 3 and a != various][:8]
    lead = lambda name: name if len(name) <= 40 else name.split(" / ")[0].split(";")[0][:40].strip()  # noqa: E731
    finds = [f"{lead(names[s[0]])} - {titles[s]}" for s, c in since.most_common(200)
             if c >= FIND_PLAYS and first[s] >= now - PROFILE_DAYS * 86400][:6]
    return {
        "lately": [names[a] for a in top],
        "favourites": _names(years, names, 8, 10, [*top, various]),
        "finds": finds,
        "genres": _genres(keys),
        "years": _decades(keys),
        "skipped": _skipped_artists(now),
    }


def _genres(plays: Counter, count: int = 6) -> list[str]:
    """Genres that take a clearly larger part of your listening than of your library."""
    if not plays:
        return []
    conn = library_cache.ensure_db_initialized()
    try:
        library = dict(conn.execute("SELECT genre, COUNT(*) FROM track_genres GROUP BY genre"))
        tracks = conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0] or 1
        mine: Counter = Counter()
        keys = list(plays)
        for i in range(0, len(keys), 900):
            part = keys[i:i + 900]
            for rk, genre in conn.execute(
                    f"SELECT rating_key, genre FROM track_genres WHERE rating_key IN ({','.join('?' * len(part))})", part):
                mine[genre] += plays[rk]
    except Exception as e:
        logger.debug("Genres of the listener unavailable: %s", e)
        return []
    finally:
        conn.close()
    total = sum(plays.values())
    gain = {g: c * math.log((c / total) / (library.get(g, 1) / tracks)) for g, c in mine.items() if c >= 0.02 * total}
    return [g for g, v in sorted(gain.items(), key=lambda x: -x[1]) if v > 0.15 * mine[g]][:count]


def _decades(plays: Counter) -> list[str]:
    """How the listening is spread over the decades, by the earliest year the library has for each song."""
    years: dict[tuple[str, str], int] = {}
    songs: dict[str, tuple[str, str]] = {}
    conn = library_cache.ensure_db_initialized()
    try:
        for rk, artist, title, year in conn.execute("SELECT rating_key, primary_artist, norm_title, year FROM tracks"):
            song = (artist or "", title or "")
            if rk in plays:
                songs[rk] = song
            if year:
                years[song] = min(years.get(song, 9999), year)
    finally:
        conn.close()
    count: Counter = Counter()
    for rk, n in plays.items():
        if year := years.get(songs.get(rk, ("", ""))):
            count[year // 10 * 10] += n
    total = sum(count.values())
    return [f"{d}s {round(100 * n / total)}%" for d, n in sorted(count.items()) if n >= 0.04 * total]


def _skipped_artists(now: float, days: int = 180) -> list[str]:
    """Artists skipped at least twice in Roon, and more often than sat through."""
    try:
        from backend import roon_plays

        skipped, heard = Counter(), Counter()
        for _, _, outcome, artist, _ in roon_plays.plays_with_titles(int(now - days * 86400)):
            (skipped if outcome == "skipped" else heard)[artist] += outcome != "stopped"
        return [a for a, n in skipped.most_common(5) if a and n >= 2 and n > heard[a]]
    except Exception as e:
        logger.debug("Skipped artists unavailable: %s", e)
        return []


def profile_text(p: dict[str, list[str]] | None = None) -> str:
    """The profile for the AI prompt; empty when there is nothing to say."""
    p = p if p is not None else profile()
    lines = [f"- {label}: {', '.join(p[key])}" for key, label in (
        ("lately", "Artists on repeat lately"), ("favourites", "Favourites of the past years"),
        ("finds", "Recent finds they kept playing"), ("genres", "Genres they play more than average"),
        ("years", "What they play, by decade"),
        ("skipped", "Artists they tend to skip")) if p.get(key)]
    if not lines:
        return ""
    return ("About this listener, learned from what they really play. The request comes first; use this to choose "
            "between tracks that fit it equally well. Do not simply pick these artists: look for what someone who "
            "loves them would love.\n" + "\n".join(lines))


def status() -> dict[str, Any]:
    """For /api/health and the insights page."""
    rng = random.Random(0)
    results = outcomes()
    draws = [shares(rng, results) for _ in range(200)]
    return {"own": {g: round(v, 2) for g, v in own_mix().items()},
            "target": {g: round(sum(d[g] for d in draws) / len(draws), 2) for g in GROUPS},
            "results": results}
