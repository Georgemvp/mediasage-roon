"""Fork addition: genres guessed from a prompt are a preference, not a gate.

Genre tags in a real library are patchy: "melancholic indie from the 90s" became the tags Alternative and Indie Pop, which
10 of 70,000 tracks carry, and the playlist had 4 tracks. When too few tracks have the guessed genres, everything
in those years may take part; tracks with the tag, and artists the AI thinks fit the request, get a head start."""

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


def bonuses(tagged: set[str], tracks: list[Any], names: list[str]) -> dict[str, float]:
    """rating_key -> bonus for tracks with the genre tag, by an artist who has such a track, or by a named artist."""
    fits = {simplify_string(n) for n in names} | {simplify_string(t.artist) for t in tracks if t.rating_key in tagged}
    fits -= {"", simplify_string("Various Artists")}
    found = {t.rating_key: BONUS for t in tracks if t.rating_key in tagged or simplify_string(t.artist) in fits}
    logger.info("Beyond the genre tags: %d tagged, %d artists named, %d of %d tracks get a bonus",
                len(tagged), len(names), len(found), len(tracks))
    return found
