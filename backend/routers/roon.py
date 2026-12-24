"""Roon control & Now Playing API routes."""

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import roon_control, runlog, scheduler

router = APIRouter(prefix="/api/roon", tags=["roon"])


class RoonPlayRequest(BaseModel):
    zone_id: str
    schedule_id: str | None = None
    title: str | None = None
    shuffle: bool = False


class RoonTransportRequest(BaseModel):
    zone_id: str
    action: Literal["playpause", "play", "pause", "next", "previous", "stop"]


class RoonVolumeRequest(BaseModel):
    zone_id: str
    how: Literal["absolute", "relative", "mute", "unmute"] = "absolute"
    value: float = 0.0


class RoonPlayAlbumRequest(BaseModel):
    zone_id: str
    artist: str
    album: str = ""
    title: str = ""


@router.get("")
async def roon_state() -> dict:
    """Roon extension connection status and available zones (with volume info)."""
    return await asyncio.to_thread(roon_control.status)


@router.get("/now")
async def roon_now() -> dict:
    """What the zones are playing right now, matched to the library."""
    return {"zones": await asyncio.to_thread(roon_control.now_playing)}


@router.get("/playlist")
async def roon_playlist(title: str) -> dict:
    """What Roon currently has inside a playlist (read-only)."""
    try:
        titles = await asyncio.to_thread(roon_control.playlist_titles, title)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"found": titles is not None, "titles": titles or []}


@router.post("/play")
async def roon_play(request: RoonPlayRequest) -> dict:
    """Play a generated playlist on a Roon zone."""
    title = request.title
    if request.schedule_id:
        schedule = await asyncio.to_thread(scheduler.get_schedule, request.schedule_id)
        if not schedule:
            raise HTTPException(status_code=404, detail="Schedule not found")
        title = schedule["playlist_title"]
    if not title:
        raise HTTPException(status_code=400, detail="Name a schedule or a playlist title")
    try:
        await asyncio.to_thread(roon_control.play_playlist, request.zone_id, title, request.shuffle)
    except RuntimeError as e:
        runlog.write("roon", {"zone_id": request.zone_id, "title": title, "shuffle": request.shuffle,
                              "ok": False, "error": str(e)})
        raise HTTPException(status_code=409, detail=str(e))
    runlog.write("roon", {"zone_id": request.zone_id, "title": title, "shuffle": request.shuffle, "ok": True})
    return {"playing": title}


@router.post("/control")
async def roon_transport(request: RoonTransportRequest) -> dict:
    """Transport control (play/pause/next/previous/stop) on a Roon zone."""
    try:
        await asyncio.to_thread(roon_control.transport, request.zone_id, request.action)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"ok": True, "action": request.action}


@router.post("/volume")
async def roon_volume(request: RoonVolumeRequest) -> dict:
    """Adjust volume or mute on a Roon zone."""
    try:
        await asyncio.to_thread(roon_control.volume, request.zone_id, request.how, request.value)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"ok": True}


@router.post("/play-album")
async def roon_play_album(request: RoonPlayAlbumRequest) -> dict:
    """Play an album (or a single track if title is given) from Roon's library."""
    try:
        if request.title:
            await asyncio.to_thread(roon_control.play_track, request.zone_id, request.artist, request.title, request.album)
            return {"playing": f"{request.artist} - {request.title}"}
        await asyncio.to_thread(roon_control.play_album, request.zone_id, request.artist, request.album)
        return {"playing": f"{request.artist} - {request.album}"}
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
