"""Fork addition: start a generated playlist on a Roon zone.

MediaSage registers as a Roon extension ("MediaSage") on ROON_CORE_HOST:ROON_CORE_PORT (default
host.docker.internal:9330). The first time, enable it once in Roon: Settings -> Extensions. The token Roon
hands out is kept in data/roon_token.txt, so that is a one-time step. Roon knows the generated playlists
through the M3U8 files in ROON_PLAYLIST_DIR, by file name, which is the playlist title.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

from backend import library_cache

logger = logging.getLogger(__name__)

APPINFO = {
    "extension_id": "nl.mediasage.roon",
    "display_name": "MediaSage",
    "display_version": "1.0",
    "publisher": "MediaSage (fork)",
    "email": "noreply@example.com",
    "website": "https://github.com/ecwilsonaz/mediasage",
}

_state: dict[str, Any] = {"api": None, "status": "off", "error": None, "since": None}
_lock = threading.Lock()


def enabled() -> bool:
    return (os.environ.get("ROON_CONTROL") or "on").lower() not in ("off", "0", "false", "no")


def _token_path():
    return library_cache.DATA_DIR / "roon_token.txt"


def _connect() -> None:
    from roonapi import RoonApi

    host = os.environ.get("ROON_CORE_HOST") or "host.docker.internal"
    port = int(os.environ.get("ROON_CORE_PORT") or 9330)
    path = _token_path()
    token = path.read_text().strip() if path.exists() else None
    while enabled():
        try:
            _state.update(status="waiting" if not token else "connecting", error=None)
            api = RoonApi(APPINFO, token, host, port, blocking_init=True)
            if api.token:
                path.write_text(api.token)
                token = api.token
            _state.update(api=api, status="connected", since=time.time())
            logger.info("Roon: connected to the Core at %s:%s", host, port)
            # Fork addition: watch what is played, for exact skips (backend/roon_plays.py)
            from backend import roon_plays

            api.register_state_callback(roon_plays.on_state(api), event_filter=["zones_changed", "zones_seek_changed"])
            # roonapi reconnects by itself; watch for it giving up
            while enabled() and api.ready:
                time.sleep(30)
            _state.update(status="lost")
        except Exception as e:
            _state.update(status="error", error=str(e)[:200])
            logger.warning("Roon connection failed: %s", e)
        time.sleep(60)


def start() -> None:
    """Connect in the background (idempotent). Never raises."""
    if not enabled():
        return
    with _lock:
        if _state.get("thread") and _state["thread"].is_alive():
            return
        try:
            import roonapi  # noqa: F401
        except ImportError:
            _state.update(status="error", error="roonapi is not installed")
            return
        t = threading.Thread(target=_connect, name="roon-control", daemon=True)
        _state["thread"] = t
        t.start()


def zones() -> list[dict[str, Any]]:
    api = _state.get("api")
    if not api or _state["status"] != "connected":
        return []
    out = []
    for zone_id, z in (api.zones or {}).items():
        now = (z.get("now_playing") or {}).get("three_line") or {}
        out.append({"id": zone_id, "name": z.get("display_name") or "?", "state": z.get("state") or "",
                    "now_playing": " - ".join(filter(None, [now.get("line2"), now.get("line1")]))})
    return sorted(out, key=lambda z: z["name"].lower())


_matched: dict[tuple[str, str], dict[str, str] | None] = {}


def now_playing() -> list[dict[str, Any]]:
    """Zones with a track loaded: what, how far, and the library track it is (None when it is not in there)."""
    from backend import listening

    api = _state.get("api")
    if not api or _state["status"] != "connected":
        return []
    out = []
    for zone_id, z in (api.zones or {}).items():
        now = z.get("now_playing") or {}
        lines = now.get("three_line") or {}
        title, artist = lines.get("line1") or "", lines.get("line2") or ""
        if not title:
            continue
        if (artist, title) not in _matched:
            if len(_matched) > 500:
                _matched.clear()
            _matched[(artist, title)] = listening.library_track(artist, title)
        out.append({"zone_id": zone_id, "zone": z.get("display_name") or "?", "state": z.get("state") or "",
                    "title": title, "artist": artist, "album": lines.get("line3") or "",
                    "length": now.get("length"), "position": now.get("seek_position"),
                    **(_matched[(artist, title)] or {"rating_key": None, "album_key": None})})
    return sorted(out, key=lambda z: (z["state"] != "playing", z["zone"].lower()))


def status() -> dict[str, Any]:
    hints = {
        "waiting": "Enable 'MediaSage' once in Roon: Settings -> Extensions.",
        "connecting": "Connecting to the Roon Core...",
        "lost": "Connection to Roon lost; retrying.",
    }
    return {"enabled": enabled(), "status": _state["status"], "error": _state["error"],
            "hint": hints.get(_state["status"]), "zones": zones()}


def play_playlist(zone_id: str, title: str, shuffle: bool = False) -> None:
    """Play a playlist (by its Roon name) on a zone. Raises RuntimeError with a readable message."""
    api = _state.get("api")
    if not api or _state["status"] != "connected":
        raise RuntimeError(status()["hint"] or "Roon is not connected")
    if zone_id not in (api.zones or {}):
        raise RuntimeError("Unknown Roon zone")
    # A playlist's action list starts with "Play Now"; "Shuffle" is one of the others
    if not api.play_media(zone_id, ["Playlists", title], "Shuffle" if shuffle else None):
        raise RuntimeError(f"Roon did not find the playlist '{title}' (is it imported from the playlist folder?)")


BROWSE_PAGE = 100


_READ = {"hierarchy": "playlists", "multi_session_key": "mediasage-read"}
_read_lock = threading.Lock()


def _browse(api: Any, opts: dict[str, Any]) -> int:
    """Open a level; returns how many items it has. Roon answers with a bare string when it refuses."""
    answer = api.browse_browse({**_READ, **opts})
    if not isinstance(answer, dict):
        raise RuntimeError(f"Roon did not answer ({answer})")
    return (answer.get("list") or {}).get("count") or 0


def _load_all(api: Any, count: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    while len(items) < count:
        page = api.browse_load({**_READ, "offset": len(items), "count": BROWSE_PAGE})
        page = page.get("items") if isinstance(page, dict) else None
        if not page:
            raise RuntimeError("Roon did not give the whole list")
        items += page
    return items


def playlist_titles(title: str) -> list[str] | None:
    """The track titles Roon has for a playlist right now; None when it does not know the playlist.

    Roon reads a changed M3U8 a moment after it was written, and playing before that starts the previous contents.
    Read-only: the browse session has no zone and only opens the playlist itself, never an action in it."""
    api = _state.get("api")
    if not api or _state["status"] != "connected":
        raise RuntimeError(status()["hint"] or "Roon is not connected")
    with _read_lock:  # one browse session: two readers at once would walk each other's list
        top = _browse(api, {"pop_all": True})
        found = next((i for i in _load_all(api, top) if i.get("title") == title and i.get("hint") == "list"), None)
        if not found:
            return None
        items = _load_all(api, _browse(api, {"item_key": found["item_key"]}))
    # The first entry is the button that plays the whole list; it has no artist line
    return [i.get("title") or "" for i in items if i.get("subtitle")]
