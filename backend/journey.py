"""Fork addition: a musical journey from one track to another.

Idea from AudioMuse-AI's "song path": the playlist starts at track A, ends at track B, and every track in between
is a step through the sound space (the CLAP vectors from the RoonSage analyzer). Step i aims at the point
i/(n-1) of the way along the great circle from A to B, and prefers tracks that also sit close to the previous one,
so the line stays smooth. One track per artist and one version per song (the album original), like the mixes.

No AI picks the tracks; the AI only writes the title and the story, as for any other playlist.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Generator
from typing import Any

from backend import audio, library_cache, runlog, variety
from backend.models import GenerateResponse, Track

logger = logging.getLogger(__name__)

PREVIOUS_WEIGHT = 0.35   # how much the step from the previous track counts next to the aim along the line
CANDIDATES = 200         # nearest tracks looked at per step (the rest can't win)


def _slerp(a, b, t: float):
    import numpy as np

    dot = float(np.clip(a @ b, -1.0, 1.0))
    omega = np.arccos(dot)
    if omega < 1e-4:
        v = a + t * (b - a)
    else:
        v = (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def path(start: str, end: str, count: int, pool: list[Any], vectors=None) -> list[Any]:
    """The tracks from `start` to `end` (both included), `count` long. `pool`: Track-like objects to choose from.
    `vectors`: (keys, unit matrix, key -> row); defaults to the analyzer's sound vectors."""
    import numpy as np

    keys, matrix, index = vectors if vectors is not None else audio._embeddings()[:3]
    if start not in index or end not in index:
        raise ValueError("start or end track has no sound analysis yet")
    by_key = {t.rating_key: t for t in pool}
    first, last = by_key.get(start), by_key.get(end)
    if first is None or last is None:
        raise ValueError("start or end track is not in the library")
    pool, _ = variety.best_versions(pool, {})
    rows = np.array([index[t.rating_key] for t in pool if t.rating_key in index and t.rating_key not in (start, end)])
    if not len(rows):
        raise ValueError("no analysed tracks to travel through")
    row_track = {index[t.rating_key]: t for t in pool if t.rating_key in index}
    sub = matrix[rows]
    a, b = matrix[index[start]], matrix[index[end]]
    used_artists = {audio.primary_artist(first.artist), audio.primary_artist(last.artist)}
    used_songs = {variety.song_key(first.artist, first.title), variety.song_key(last.artist, last.title)}
    chosen = [first]
    prev = a
    steps = max(0, count - 2)
    for i in range(1, steps + 1):
        target = _slerp(a, b, i / (steps + 1))
        score = sub @ target + PREVIOUS_WEIGHT * (sub @ prev)
        top = np.argpartition(-score, min(CANDIDATES, len(score) - 1))[:CANDIDATES]
        for j in top[np.argsort(-score[top])]:
            t = row_track[int(rows[j])]
            artist, song = audio.primary_artist(t.artist), variety.song_key(t.artist, t.title)
            if artist in used_artists or song in used_songs:
                continue
            chosen.append(t)
            used_artists.add(artist)
            used_songs.add(song)
            prev = matrix[int(rows[j])]
            break
    chosen.append(last)
    return chosen


def journey_stream(start_key: str, end_key: str, track_count: int = 25, exclude_live: bool = True,
                   save_to_history: bool = True) -> Generator[str, None, None]:
    """Server-sent events in the same shape as generate_playlist_stream, so the UI shows and saves it the same way."""
    from backend.generator import _cached_track_to_model, generate_narrative
    from backend.llm_client import get_llm_client

    def emit(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    trace = runlog.Trace(source="ui", request={"journey": [start_key, end_key], "track_count": track_count})
    try:
        yield emit("progress", {"step": "fetching", "message": "Loading tracks from cache..."})
        # Live versions stay out of the way between, but a live start or end track is what was asked for
        pool = [_cached_track_to_model(t) for t in library_cache.get_tracks_by_filters(limit=0, exclude_live=False)
                if not (exclude_live and t.get("is_live")) or t["rating_key"] in (start_key, end_key)]
        yield emit("progress", {"step": "matching", "message": "Finding the way between both tracks..."})
        tracks: list[Track] = path(start_key, end_key, track_count, pool)
        trace.stage("pool", candidates=len(pool))
        first, last = tracks[0], tracks[-1]
        n = len(tracks)
        reasons = {t.rating_key: f"Stap {i + 1} van {n} op weg van {first.title} naar {last.title}."
                   for i, t in enumerate(tracks)}
        reasons[first.rating_key] = f"Het vertrekpunt: {first.title} van {first.artist}."
        reasons[last.rating_key] = f"De bestemming: {last.title} van {last.artist}."
        feats = audio.features_for(t.rating_key for t in tracks)
        energy = [round(feats[t.rating_key]["energy"], 2) for t in tracks
                  if (feats.get(t.rating_key) or {}).get("energy") is not None]
        trace.stage("flow", shape="journey", energy=energy)

        yield emit("progress", {"step": "narrative", "message": "Writing playlist narrative..."})
        request_text = (f"A musical journey from \"{first.title}\" by {first.artist} to \"{last.title}\" by "
                        f"{last.artist}: each track a step closer in sound")
        calls: list = []
        llm = get_llm_client()
        selections = [{"artist": t.artist, "title": t.title, "reason": reasons[t.rating_key]} for t in tracks]
        title, narrative = generate_narrative(selections, llm, request_text, calls) if llm else (
            f"Van {first.title} naar {last.title}", "")
        trace.stage("narrative", title=title, chars=len(narrative))
        yield emit("narrative", {"playlist_title": title, "narrative": narrative, "track_reasons": reasons,
                                 "user_request": request_text})
        yield emit("progress", {"step": "complete", "message": "Playlist ready!"})

        result = GenerateResponse(tracks=tracks, token_count=sum(c.total_tokens for c in calls),
                                  estimated_cost=sum(c.estimated_cost() for c in calls), playlist_title=title,
                                  narrative=narrative, track_reasons=reasons)
        data = [t.model_dump(mode="json") for t in result.tracks]
        for i in range(0, len(data), 5):
            yield emit("tracks", {"batch": data[i:i + 5], "index": i})
        complete: dict[str, Any] = {"track_count": n, "token_count": result.token_count,
                                    "estimated_cost": result.estimated_cost, "playlist_title": title,
                                    "narrative": narrative, "track_reasons": reasons}
        if save_to_history:
            try:
                complete["result_id"] = library_cache.save_result(
                    result_type="seed_playlist", title=title, prompt=request_text,
                    snapshot=result.model_dump(mode="json"), track_count=n, art_rating_key=first.rating_key,
                    subtitle=f"Van {first.title} naar {last.title} · {n} tracks", request=None)
            except Exception as e:
                logger.warning("Failed to save journey: %s", e)
        trace.finish("ok", cost=result.estimated_cost, tokens=result.token_count, title=title,
                     tracks=[{"rating_key": t.rating_key, "artist": t.artist, "title": t.title} for t in tracks])
        complete["run_id"] = trace.run_id
        yield emit("complete", complete)
        yield ": heartbeat\n\n"
    except ValueError as e:
        trace.finish("error", error=str(e))
        yield emit("error", {"message": str(e)})
    except Exception as e:
        logger.exception("Journey failed")
        trace.finish("error", error=str(e), exc=e)
        yield emit("error", {"message": str(e)})
