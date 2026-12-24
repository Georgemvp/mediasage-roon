"""Health liveness, run logs, insights, listening & audio-sound routes."""

import asyncio
import time

from fastapi import APIRouter, HTTPException, Query

from backend import audio, listening, runlog, scheduler

router = APIRouter(prefix="/api", tags=["insights"])


def sound_summary(f: dict) -> dict:
    return {
        "bpm": round(f["bpm"]) if f.get("bpm") and (f.get("bpm_conf") or 0) >= audio.BPM_CONFIDENT else None,
        "camelot": f.get("camelot") if audio.key_sure(f) else None,
        "energy": round(f["energy"], 2) if f.get("energy") is not None else None,
    }


@router.get("/livez")
async def livez() -> dict[str, str]:
    """Fast non-blocking liveness probe for Docker HEALTHCHECK."""
    return {"status": "ok"}


@router.get("/logs/{kind}")
async def run_logs(
    kind: str,
    limit: int = Query(50, ge=1, le=1000),
    schedule_id: str | None = None,
    run_id: str | None = None,
) -> dict:
    """The run logs, newest first (runs, refreshes, feedback, votes, roon, plays)."""
    if kind not in {"runs", "refreshes", "feedback", "votes", "roon", "plays"}:
        raise HTTPException(status_code=404, detail="Unknown log")
    return {"records": await asyncio.to_thread(runlog.read, kind, limit, schedule_id=schedule_id, run_id=run_id)}


@router.get("/listening/ideas")
async def listening_ideas() -> dict:
    """Artists to suggest a playlist from: usual at this moment, lately on repeat, and long not heard."""
    return await asyncio.to_thread(listening.ideas)


@router.get("/listening/recent")
async def listening_recent() -> dict:
    """Last heard tracks and artists of the month (ListenBrainz + Roon)."""
    return await asyncio.to_thread(listening.recent)


@router.get("/taste/profile")
async def taste_profile() -> dict:
    """Who the listener is according to their listens, and the familiar / new mix the playlists aim for."""
    from backend import balance

    def build() -> dict:
        who = balance.profile()
        return {**balance.status(), "profile": who,
                "albums": balance.artist_albums([*who.get("lately", []), *who.get("favourites", [])])}

    return await asyncio.to_thread(build)


@router.get("/tracks/taste")
async def tracks_taste(keys: str = Query(..., max_length=4000)) -> dict:
    """Per track (comma-separated rating keys): heard before / known artist / new artist, and its place in your taste."""
    from backend import balance

    wanted = [k for k in keys.split(",") if k.isdigit()][:200]
    return {"tracks": await asyncio.to_thread(balance.describe, wanted)}


@router.get("/tracks/sound")
async def tracks_sound(keys: str = Query(..., max_length=4000)) -> dict:
    """Tempo, key and energy per track (comma-separated rating keys)."""
    wanted = [k for k in keys.split(",") if k.isdigit()][:200]
    feats = await asyncio.to_thread(audio.features_for, wanted)
    return {"tracks": {k: sound_summary(f) for k, f in feats.items()}}


@router.get("/listening/week")
async def listening_week(days: int = Query(7, ge=1, le=31)) -> dict:
    """How generated playlists were listened to lately."""
    def build() -> dict:
        listening.sync()
        schedules = scheduler.list_schedules()
        runs = {s["id"]: scheduler.history(s["id"], limit=40) for s in schedules}
        keys = {s["id"]: scheduler.recent_run_keys(s["id"], 40) for s in schedules}
        summary = listening.week_summary(schedules, runs, keys, days)
        from backend import run_insights

        found = run_insights.analyse(runlog.log_dir(), 30)["findings"]
        summary["finding"] = run_insights.finding_text(found[0]) if found else None
        return summary

    return await asyncio.to_thread(build)


@router.get("/insights")
async def run_insights_endpoint(days: int = Query(30, ge=1, le=365)) -> dict:
    """What the run logs say (skip rates, clear differences, slow stages)."""
    from backend import run_insights

    return await asyncio.to_thread(run_insights.analyse, runlog.log_dir(), days)


@router.get("/listening")
async def listening_overview(fresh: bool = Query(False)) -> dict:
    """ListenBrainz feedback per scheduled playlist (cached for 5 minutes)."""
    from backend import main as main_mod

    if not listening.enabled():
        return {"status": listening.status(), "playlists": {}}
    cached = main_mod._listening_cache.get("data")
    if fresh or not cached or time.time() - main_mod._listening_cache.get("at", 0) > 300:
        cached = await asyncio.to_thread(main_mod._listening_overview)
        main_mod._listening_cache.update(data=cached, at=time.time())
    return cached
