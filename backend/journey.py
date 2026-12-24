"""Fork addition: a musical journey from one track to another.

The playlist starts at track A, ends at track B, and every track in between is found via beam search
through the sound space (CLAP vectors), optimizing SLERP progress along the great circle from A to B,
previous-step smoothness, audio transition quality (BPM/Camelot/energy), and a gentle taste bonus,
while respecting artist/song deduplication and explicit track bans.

No AI picks the tracks; the AI only writes the title and the story, as for any other playlist.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Generator
from typing import Any

from backend import audio, library_cache, runlog, variety
from backend.models import GenerateResponse, Track

logger = logging.getLogger(__name__)

PREVIOUS_WEIGHT = 0.35   # smoothness relative to SLERP target
TRANSITION_WEIGHT = 0.25 # penalty for rough BPM/Camelot/energy jumps
TASTE_WEIGHT = 0.08      # subtle nudge toward tracks matching listener taste
CANDIDATES = 200         # initial candidate slice per step
CANDIDATES_WIDE = 1000   # wider fallback when dedup exhausts CANDIDATES
BEAM_WIDTH = 8


def _slerp(a, b, t: float):
    import numpy as np

    dot = float(np.clip(a @ b, -1.0, 1.0))
    omega = float(np.arccos(dot))
    if omega < 1e-4:
        v = a + t * (b - a)
    elif math.pi - omega < 1e-4:
        # Antipodal vectors: pick a deterministic orthogonal direction to avoid sin(pi) == 0 NaN
        ortho = np.zeros_like(a)
        ortho[int(np.argmin(np.abs(a)))] = 1.0
        ortho = ortho - float(ortho @ a) * a
        ortho /= max(float(np.linalg.norm(ortho)), 1e-9)
        v = math.cos(t * math.pi) * a + math.sin(t * math.pi) * ortho
    else:
        s = math.sin(omega)
        v = (math.sin((1 - t) * omega) * a + math.sin(t * omega) * b) / s
    return v / max(float(np.linalg.norm(v)), 1e-9)


def path(
    start: str, end: str, count: int, pool: list[Any], vectors=None,
    feats: dict[str, dict[str, Any]] | None = None,
    taste_bonus: dict[str, float] | None = None,
    banned: set[str] | None = None,
) -> list[Any]:
    """Beam-search journey from `start` to `end` (both included), `count` long."""
    import numpy as np

    keys, matrix, index = vectors if vectors is not None else audio._embeddings()[:3]
    if start not in index or end not in index:
        raise ValueError("start or end track has no sound analysis yet")
    by_key = {t.rating_key: t for t in pool}
    first, last = by_key.get(start), by_key.get(end)
    if first is None or last is None:
        raise ValueError("start or end track is not in the library")
    banned = banned or set()
    feats = feats or {}
    taste_bonus = taste_bonus or {}

    pool, _ = variety.best_versions(pool, taste_bonus)
    eligible = [
        t for t in pool
        if t.rating_key in index and t.rating_key not in (start, end) and t.rating_key not in banned
    ]
    if not eligible:
        raise ValueError("no analysed tracks to travel through")
    rows = np.array([index[t.rating_key] for t in eligible], dtype=np.int32)
    row_track = {index[t.rating_key]: t for t in eligible}
    sub = matrix[rows]
    t_bonus = np.array([taste_bonus.get(t.rating_key, 0.0) for t in eligible], dtype=np.float32)

    a, b = matrix[index[start]], matrix[index[end]]
    base_artists = {audio.primary_artist(first.artist), audio.primary_artist(last.artist)}
    base_songs = {variety.song_key(first.artist, first.title), variety.song_key(last.artist, last.title)}
    steps = max(0, count - 2)
    # Beam state: (cumulative_score, chosen_tracks, prev_vec, used_artists, used_songs)
    beams = [(0.0, [first], a, set(base_artists), set(base_songs))]

    for i in range(1, steps + 1):
        target = _slerp(a, b, i / (steps + 1))
        base_target = sub @ target
        next_beams = []
        for score_acc, chosen, prev, ua, us in beams:
            step_scores = base_target + PREVIOUS_WEIGHT * (sub @ prev) + TASTE_WEIGHT * t_bonus
            added = 0
            limit = min(CANDIDATES, len(step_scores))
            top = np.argpartition(-step_scores, max(0, limit - 1))[:limit]
            order = top[np.argsort(-step_scores[top])]
            prev_feat = feats.get(chosen[-1].rating_key)

            def _consider(indices):
                nonlocal added
                for j in indices:
                    t = row_track[int(rows[j])]
                    artist, song = audio.primary_artist(t.artist), variety.song_key(t.artist, t.title)
                    if artist in ua or song in us:
                        continue
                    pen = audio.transition_penalty(prev_feat, feats.get(t.rating_key)) if feats else 0.0
                    s = score_acc + float(step_scores[j]) - TRANSITION_WEIGHT * pen
                    next_beams.append((s, [*chosen, t], matrix[int(rows[j])], ua | {artist}, us | {song}))
                    added += 1
                    if added >= 3:
                        return

            _consider(order)
            if added == 0 and len(step_scores) > limit:
                wide = min(CANDIDATES_WIDE, len(step_scores))
                top_w = np.argpartition(-step_scores, max(0, wide - 1))[:wide]
                _consider(top_w[np.argsort(-step_scores[top_w])])
            if added == 0:
                next_beams.append((score_acc, chosen, prev, ua, us))

        next_beams.sort(key=lambda item: item[0], reverse=True)
        # Keep top unique endpoints for diversity in beam
        seen_paths: set[tuple[str, ...]] = set()
        pruned = []
        for item in next_beams:
            sig = tuple(t.rating_key for t in item[1])
            if sig in seen_paths:
                continue
            seen_paths.add(sig)
            pruned.append(item)
            if len(pruned) >= BEAM_WIDTH:
                break
        beams = pruned

    # Finalize: include smooth arrival score into `last`
    last_feat = feats.get(last.rating_key)
    best = max(
        beams,
        key=lambda item: item[0] + PREVIOUS_WEIGHT * float(item[2] @ b)
        - (TRANSITION_WEIGHT * audio.transition_penalty(feats.get(item[1][-1].rating_key), last_feat) if feats else 0.0),
    )
    return [*best[1], last]


def _step_reasons(tracks: list[Track]) -> dict[str, str]:
    from backend.generator import playlist_language

    first, last = tracks[0], tracks[-1]
    n = len(tracks)
    is_dutch = (playlist_language() or "Dutch").lower() == "dutch"
    if is_dutch:
        reasons = {
            t.rating_key: f"Stap {i + 1} van {n} op weg van {first.title} naar {last.title}."
            for i, t in enumerate(tracks)
        }
        reasons[first.rating_key] = f"Het vertrekpunt: {first.title} van {first.artist}."
        reasons[last.rating_key] = f"De bestemming: {last.title} van {last.artist}."
        return reasons
    reasons = {
        t.rating_key: f"Step {i + 1} of {n} on the way from {first.title} to {last.title}."
        for i, t in enumerate(tracks)
    }
    reasons[first.rating_key] = f"Starting point: {first.title} by {first.artist}."
    reasons[last.rating_key] = f"Destination: {last.title} by {last.artist}."
    return reasons


def journey_stream(start_key: str, end_key: str, track_count: int = 25, exclude_live: bool = True,
                   save_to_history: bool = True) -> Generator[str, None, None]:
    """Server-sent events in the same shape as generate_playlist_stream, so the UI shows and saves it the same way."""
    from types import SimpleNamespace

    from backend import listening, taste
    from backend.generator import _cached_track_to_model, generate_narrative
    from backend.llm_client import get_llm_client

    def emit(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    trace = runlog.Trace(source="ui", request={"journey": [start_key, end_key], "track_count": track_count})
    try:
        yield emit("progress", {"step": "fetching", "message": "Loading tracks from cache..."})
        # Load lightweight objects for pathfinding, hydrate full Pydantic Track models only for final ~25 picks
        raw_rows = library_cache.get_tracks_by_filters(limit=0, exclude_live=False)
        by_key_raw = {t["rating_key"]: t for t in raw_rows}
        pool = [
            SimpleNamespace(rating_key=t["rating_key"], artist=t.get("artist") or "", title=t.get("title") or "",
                            album=t.get("album") or "", year=t.get("year"), is_live=t.get("is_live"))
            for t in raw_rows
            if not (exclude_live and t.get("is_live")) or t["rating_key"] in (start_key, end_key)
        ]
        yield emit("progress", {"step": "matching", "message": "Finding the way between both tracks..."})
        banned_keys: set[str] = set()
        taste_scores: dict[str, float] = {}
        try:
            banned_keys = set(listening.banned()) - {start_key, end_key}
        except Exception:
            pass
        try:
            if audio.has_embeddings():
                taste_scores, _ = taste.bonuses()
        except Exception:
            pass
        chosen_lite = path(start_key, end_key, track_count, pool, taste_bonus=taste_scores, banned=banned_keys)
        tracks: list[Track] = [_cached_track_to_model(by_key_raw[t.rating_key]) for t in chosen_lite]
        trace.stage("pool", candidates=len(pool))
        first, last = tracks[0], tracks[-1]
        n = len(tracks)
        reasons = _step_reasons(tracks)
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
