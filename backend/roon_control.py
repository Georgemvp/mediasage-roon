"""Fork addition: start playlists, control playback, and track Now Playing on Roon zones.

MediaSage registers as a Roon extension ("MediaSage") on ROON_CORE_HOST:ROON_CORE_PORT (default
host.docker.internal:9330), with optional SOOD discovery fallback when direct connects fail.
The first time, enable it once in Roon: Settings -> Extensions. The token Roon hands out is kept
in data/roon_token.txt atomically. Roon knows the generated playlists through the M3U8 files in
ROON_PLAYLIST_DIR, by file name, which is the playlist title.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from backend import library_cache, roon_export

logger = logging.getLogger(__name__)

APPINFO = {
    "extension_id": "nl.mediasage.roon",
    "display_name": "MediaSage",
    "display_version": "1.1",
    "publisher": "MediaSage (fork)",
    "email": "noreply@example.com",
    "website": "https://github.com/ecwilsonaz/mediasage",
}

_state: dict[str, Any] = {"api": None, "status": "off", "error": None, "since": None}
_state_lock = threading.Lock()
_stop_event = threading.Event()
_matched: dict[tuple[str, str], dict[str, str] | None] = {}
_matched_lock = threading.Lock()
_read_lock = threading.Lock()

BROWSE_PAGE = 100
_READ = {"hierarchy": "playlists", "multi_session_key": "mediasage-read"}
_VALID_TRANSPORT = {"playpause", "play", "pause", "next", "previous", "stop"}


def enabled() -> bool:
    return (os.environ.get("ROON_CONTROL") or "on").lower() not in ("off", "0", "false", "no")


def _token_path() -> Path:
    return library_cache.DATA_DIR / "roon_token.txt"


def _write_token(path: Path, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(path.parent),
            prefix=".roon_token.", suffix=".tmp", delete=False,
        ) as tmp:
            tmp.write(token.strip())
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, path)
    except OSError as e:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        logger.warning("Failed to save Roon token atomically: %s", e)


def _stop_api(api: Any) -> None:
    if api is None:
        return
    try:
        api.stop()
    except Exception as e:
        logger.debug("Error stopping previous RoonApi instance: %s", e)


def _api_alive(api: Any) -> bool:
    """Check whether roonapi's underlying WebSocket session is still live."""
    if not api or not getattr(api, "ready", False):
        return False
    sock = getattr(api, "_roonsocket", None)
    if sock is not None:
        connected = getattr(sock, "connected", None)
        if connected is False:
            return False
        ws = getattr(sock, "_ws", None) or getattr(sock, "ws", None)
        if ws is not None:
            ws_sock = getattr(ws, "sock", None)
            if ws_sock is None or not getattr(ws_sock, "connected", True):
                return False
    return bool(getattr(api, "core_id", None) or getattr(api, "zones", None) is not None)


def _discover_core() -> tuple[str, int] | None:
    try:
        from roonapi import RoonDiscovery

        disc = RoonDiscovery(None)
        servers = disc.all()
        disc.stop()
        if servers:
            return str(servers[0][0]), int(servers[0][1])
    except Exception as e:
        logger.debug("Roon SOOD discovery failed: %s", e)
    return None


def _connect() -> None:
    from roonapi import RoonApi

    env_host = (os.environ.get("ROON_CORE_HOST") or "").strip()
    host = env_host or "host.docker.internal"
    port = int(os.environ.get("ROON_CORE_PORT") or 9330)
    path = _token_path()
    token = path.read_text().strip() if path.exists() else None
    backoff = 15
    failures = 0
    while enabled() and not _stop_event.is_set():
        api = None
        try:
            target_host, target_port = host, port
            if (not env_host or failures >= 3):
                found = _discover_core()
                if found:
                    target_host, target_port = found
                    logger.info("Roon SOOD discovered Core at %s:%s", target_host, target_port)
            with _state_lock:
                _state.update(status="waiting" if not token else "connecting", error=None)
            api = RoonApi(APPINFO, token, target_host, target_port, blocking_init=True)
            if _stop_event.is_set():
                _stop_api(api)
                break
            if api.token:
                _write_token(path, api.token)
                token = api.token
            elif token:
                # Token was rejected/revoked: clear so user sees 'waiting' to re-authorize
                logger.warning("Roon token appears revoked; clearing saved token")
                token = None
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                with _state_lock:
                    _state.update(api=api, status="waiting", error="Re-enable 'MediaSage' in Roon Extensions")
            with _state_lock:
                _state.update(api=api, status="connected", since=time.time(), error=None)
            backoff = 15
            failures = 0
            logger.info("Roon: connected to the Core at %s:%s", target_host, target_port)
            # Fork addition: watch what is played, for exact skips (backend/roon_plays.py)
            from backend import roon_plays

            api.register_state_callback(roon_plays.on_state(api), event_filter=["zones_changed", "zones_seek_changed"])
            ticks = 0
            while enabled() and not _stop_event.is_set() and _api_alive(api):
                _stop_event.wait(15)
                ticks += 1
                if ticks % 4 == 0:
                    roon_plays.flush(idle_only=True)
            if _stop_event.is_set():
                break
            logger.warning("Roon connection lost; will reconnect")
            with _state_lock:
                _state.update(status="lost", api=None)
            failures += 1
        except Exception as e:
            msg = str(e)[:200]
            if "401" in msg or "unauthor" in msg.lower() or "revok" in msg.lower():
                token = None
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                with _state_lock:
                    _state.update(status="waiting", error="Enable 'MediaSage' in Roon: Settings -> Extensions.", api=None)
            else:
                with _state_lock:
                    _state.update(status="error", error=msg, api=None)
            failures += 1
            logger.warning("Roon connection failed (attempt %d): %s", failures, e)
        finally:
            _stop_api(api)
            with _state_lock:
                if _state.get("api") is api:
                    _state["api"] = None
        if _stop_event.wait(backoff):
            break
        backoff = min(60, backoff * 2)


def start() -> None:
    """Connect in the background (idempotent). Never raises."""
    if not enabled():
        return
    from backend import roon_plays

    roon_plays.start_worker()
    with _state_lock:
        t = _state.get("thread")
        if t and t.is_alive():
            return
        try:
            import roonapi  # noqa: F401
        except ImportError:
            _state.update(status="error", error="roonapi is not installed")
            return
        _stop_event.clear()
        t = threading.Thread(target=_connect, name="roon-control", daemon=True)
        _state["thread"] = t
        t.start()


def stop(timeout: float = 5.0) -> None:
    """Stop the reconnect loop, flush playback tracking, and close the RoonApi session cleanly."""
    from backend import roon_plays

    _stop_event.set()
    with _state_lock:
        api = _state.get("api")
        thread = _state.get("thread")
        _state.update(api=None, status="off")
    _stop_api(api)
    try:
        roon_plays.stop_worker(timeout=timeout)
    except Exception as e:
        logger.debug("Error stopping roon_plays worker: %s", e)
    if thread and thread.is_alive():
        thread.join(timeout=timeout)


def _get_connected_api() -> Any:
    with _state_lock:
        api = _state.get("api")
        connected = _state.get("status") == "connected"
    if not api or not connected:
        raise RuntimeError(status()["hint"] or "Roon is not connected")
    return api


def _zone_volume(z: dict[str, Any]) -> dict[str, Any] | None:
    for out in z.get("outputs") or []:
        vol = out.get("volume")
        if isinstance(vol, dict):
            return {
                "output_id": out.get("output_id"),
                "type": vol.get("type"),
                "min": vol.get("min"),
                "max": vol.get("max"),
                "value": vol.get("value"),
                "step": vol.get("step"),
                "is_muted": bool(vol.get("is_muted")),
            }
    return None


def zones() -> list[dict[str, Any]]:
    with _state_lock:
        api = _state.get("api")
        connected = _state.get("status") == "connected"
    if not api or not connected:
        return []
    out = []
    for zone_id, z in (api.zones or {}).items():
        now = (z.get("now_playing") or {}).get("three_line") or {}
        entry: dict[str, Any] = {
            "id": zone_id,
            "name": z.get("display_name") or "?",
            "state": z.get("state") or "",
            "now_playing": " - ".join(filter(None, [now.get("line2"), now.get("line1")])),
        }
        vol = _zone_volume(z)
        if vol:
            entry["volume"] = vol
        out.append(entry)
    return sorted(out, key=lambda z: z["name"].lower())


def now_playing() -> list[dict[str, Any]]:
    """Zones with a track loaded: what, how far, and the library track it is (None when it is not in there)."""
    from backend import listening

    with _state_lock:
        api = _state.get("api")
        connected = _state.get("status") == "connected"
    if not api or not connected:
        return []
    out = []
    for zone_id, z in (api.zones or {}).items():
        now = z.get("now_playing") or {}
        lines = now.get("three_line") or {}
        title, artist = lines.get("line1") or "", lines.get("line2") or ""
        if not title:
            continue
        key = (artist, title)
        with _matched_lock:
            hit = _matched.get(key)
            known = key in _matched
        if not known:
            hit = listening.library_track(artist, title)
            with _matched_lock:
                if len(_matched) > 500:
                    _matched.clear()
                _matched[key] = hit
        pos = z.get("seek_position") if z.get("seek_position") is not None else now.get("seek_position")
        entry: dict[str, Any] = {
            "zone_id": zone_id,
            "zone": z.get("display_name") or "?",
            "state": z.get("state") or "",
            "title": title,
            "artist": artist,
            "album": lines.get("line3") or "",
            "length": now.get("length"),
            "position": pos,
            **(hit or {"rating_key": None, "album_key": None}),
        }
        vol = _zone_volume(z)
        if vol:
            entry["volume"] = vol
        out.append(entry)
    return sorted(out, key=lambda z: (z["state"] != "playing", z["zone"].lower()))


def status() -> dict[str, Any]:
    hints = {
        "waiting": "Enable 'MediaSage' once in Roon: Settings -> Extensions.",
        "connecting": "Connecting to the Roon Core...",
        "lost": "Connection to Roon lost; retrying.",
    }
    with _state_lock:
        st, err = _state["status"], _state["error"]
    return {"enabled": enabled(), "status": st, "error": err,
            "hint": hints.get(st), "zones": zones()}


def play_playlist(zone_id: str, title: str, shuffle: bool = False, retries: int = 3) -> None:
    """Play a playlist (by its Roon name) on a zone. Retries briefly if Roon is still reading a fresh M3U8."""
    api = _get_connected_api()
    if zone_id not in (api.zones or {}):
        raise RuntimeError("Unknown Roon zone")
    action = "Shuffle" if shuffle else None
    candidates = [title]
    safe = roon_export.safe_filename(title)
    if safe != title:
        candidates.append(safe)
    for attempt in range(max(1, retries)):
        for name in candidates:
            if api.play_media(zone_id, ["Playlists", name], action):
                return
        if attempt + 1 < retries:
            time.sleep(1.5)
    raise RuntimeError(f"Roon did not find the playlist '{title}' (is it imported from the playlist folder?)")


def transport(zone_id: str, action: str) -> None:
    """Control playback on a Roon zone (playpause, play, pause, next, previous, stop)."""
    act = (action or "").strip().lower()
    if act not in _VALID_TRANSPORT:
        raise ValueError(f"Unsupported transport action: {action}")
    api = _get_connected_api()
    if zone_id not in (api.zones or {}):
        raise RuntimeError("Unknown Roon zone")
    api.playback_control(zone_id, act)


def volume(zone_id: str, how: str = "absolute", value: float = 0.0) -> None:
    """Adjust volume ('absolute', 'relative') or mute ('mute' / 'unmute') on a zone's primary output."""
    api = _get_connected_api()
    zone = (api.zones or {}).get(zone_id)
    if not zone:
        raise RuntimeError("Unknown Roon zone")
    output = next((o for o in (zone.get("outputs") or []) if isinstance(o.get("volume"), dict)), None)
    if not output:
        raise RuntimeError("This Roon zone has no controllable volume")
    oid = output["output_id"]
    mode = (how or "absolute").strip().lower()
    if mode in ("mute", "unmute"):
        api.mute(oid, mode == "mute")
    elif mode in ("absolute", "relative"):
        api.change_volume(oid, int(round(value)), method=mode)
    else:
        raise ValueError(f"Unsupported volume mode: {how}")


def play_album(zone_id: str, artist: str, album: str) -> None:
    """Play an album from Roon's library on a zone."""
    api = _get_connected_api()
    if zone_id not in (api.zones or {}):
        raise RuntimeError("Unknown Roon zone")
    paths = [
        ["Library", "Artists", artist, album],
        ["Library", "Albums", album],
    ]
    for path in paths:
        if api.play_media(zone_id, [p for p in path if p]):
            return
    raise RuntimeError(f"Roon did not find the album '{artist} - {album}'")


def play_track(zone_id: str, artist: str, title: str, album: str = "") -> None:
    """Play a single track from Roon's library on a zone."""
    api = _get_connected_api()
    if zone_id not in (api.zones or {}):
        raise RuntimeError("Unknown Roon zone")
    paths = []
    if artist and album:
        paths.append(["Library", "Artists", artist, album, title])
    if artist:
        paths.append(["Library", "Artists", artist, title])
    paths.append(["Library", "Tracks", title])
    for path in paths:
        if api.play_media(zone_id, path):
            return
    raise RuntimeError(f"Roon did not find the track '{artist} - {title}'")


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
    api = _get_connected_api()
    with _read_lock:  # one browse session: two readers at once would walk each other's list
        top = _browse(api, {"pop_all": True})
        names = {title, roon_export.safe_filename(title)}
        found = next((i for i in _load_all(api, top) if i.get("title") in names and i.get("hint") == "list"), None)
        if not found:
            return None
        items = _load_all(api, _browse(api, {"item_key": found["item_key"]}))
    # The first entry is the button that plays the whole list; it has no artist line
    return [i.get("title") or "" for i in items if i.get("subtitle")]
