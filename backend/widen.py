"""Fork addition: genres guessed from a prompt are a preference, not a gate.

Genre tags in a real library are patchy: "melancholic indie from the 90s" became the tags Alternative and Indie Pop, which
10 of 70,000 tracks carry, and the playlist had 4 tracks; "in the style of Radiohead" became 150 tags, Gabber included.
So the AI also names artists that fit the request: their tracks always take part and get a head start. When too few
tracks have the guessed genres, everything in those years may take part."""

import logging
from typing import Any

from backend.plex_client import simplify_string

logger = logging.getLogger(__name__)

TOO_FEW = 500          # below this many tagged tracks the AI has no real choice
BONUS = 3.0            # about as much as three matching moods
ARTISTS_SYSTEM = """You know music very well. Name up to 100 artists whose work fits the request, well-known and lesser-known,
that a music lover could have in their collection. Respect the language, era and style asked for.
Return ONLY a JSON array of artist names, like ["Artist One", "Artist Two"]."""


def fitting_artists(llm_client: Any, prompt: str) -> tuple[list[str], Any]:
    """Artists that fit the request. Returns (names, LLM response or None). Never raises."""
    try:
        response = llm_client.analyze(f"Request: {prompt}", ARTISTS_SYSTEM)
        names = llm_client.parse_json_response(response)
    except Exception as e:
        logger.warning("Asking for fitting artists failed: %s", e)
        return [], None
    if not isinstance(names, list):
        return [], response
    return [n for n in names if isinstance(n, str) and n.strip()][:150], response


def widen(pool: list[Any], everything: list[Any], names: list[str]) -> tuple[list[Any], dict[str, float]]:
    """(pool, bonus per track). Enough tagged tracks: those plus everything by the named artists, whatever its tag.
    Too few: everything, with the tag counting as a preference."""
    if len(pool) >= TOO_FEW:
        found = bonuses(set(), everything, names)
        have = {t.rating_key for t in pool}
        return pool + [t for t in everything if t.rating_key in found and t.rating_key not in have], found
    return everything, bonuses({t.rating_key for t in pool}, everything, names)


def bonuses(tagged: set[str], tracks: list[Any], names: list[str]) -> dict[str, float]:
    """rating_key -> bonus for tracks with the genre tag, by an artist who has such a track, or by a named artist."""
    from backend import audio

    excluded = {"", simplify_string("Various Artists"), audio.primary_artist("Various Artists")}

    def keys_for(artist: str) -> set[str]:
        return {simplify_string(artist), audio.primary_artist(artist)} - excluded

    fits: set[str] = set()
    for n in names:
        fits |= keys_for(n)
    for t in tracks:
        if t.rating_key in tagged:
            fits |= keys_for(t.artist)
    found = {
        t.rating_key: BONUS
        for t in tracks
        if t.rating_key in tagged or bool(keys_for(t.artist) & fits)
    }
    logger.info("Beyond the genre tags: %d tagged, %d artists named, %d of %d tracks get a bonus",
                len(tagged), len(names), len(found), len(tracks))
    return found
