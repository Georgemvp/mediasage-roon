"""Saved prompt & filter presets API routes."""

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import library_cache

router = APIRouter(prefix="/api/presets", tags=["presets"])


class CreatePresetRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    prompt: str = Field(..., min_length=1, max_length=1000)
    filters: dict[str, Any] = Field(default_factory=dict)


@router.get("")
async def get_presets() -> dict[str, Any]:
    return {"presets": await asyncio.to_thread(library_cache.list_presets)}


@router.post("", status_code=201)
async def create_preset(request: CreatePresetRequest) -> dict[str, Any]:
    return await asyncio.to_thread(library_cache.save_preset, request.name, request.prompt, request.filters)


@router.delete("/{preset_id}", status_code=204)
async def remove_preset(preset_id: str) -> None:
    deleted = await asyncio.to_thread(library_cache.delete_preset, preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Preset not found")
