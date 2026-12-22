"""Mirror saved Plex playlists to Roon as M3U8 files.

Roon has no API for writing playlists, but it imports .m3u/.m3u8 files it finds in a watched
folder. When ROON_PLAYLIST_DIR is set (a folder inside a Roon watched folder, e.g.
``/Volumes/Music/_Playlists``), every playlist MediaSage creates or refreshes in Plex is also
written there, track paths relative to that folder. Scheduled refreshes rewrite the file, and
Roon picks up the change by itself.

Paths come from Plex, so they are the paths on the Plex host. For relative paths to resolve, the
playlist folder must be mounted into the container at the same path it has on that host (bind
mount ``/Volumes/Music/_Playlists:/Volumes/Music/_Playlists``). If Plex and Roon see the music
under different roots, set ROON_PATH_FROM / ROON_PATH_TO to rewrite the prefix.

Export failures never fail the Plex save: they are logged and reported alongside the result.
"""

import logging
import os
import posixpath
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_UNSAFE = re.compile(r'[/\\:*?"<>|\x00-\x1f]')


def playlist_dir() -> str:
    """The Roon playlist folder, or "" when the export is off."""
    return os.environ.get("ROON_PLAYLIST_DIR", "").strip()


def is_enabled() -> bool:
    return bool(playlist_dir())


def safe_filename(name: str) -> str:
    cleaned = _UNSAFE.sub("-", name).strip(" .")
    return (cleaned or "MediaSage playlist")[:150]


def _map_path(path: str) -> str:
    src = os.environ.get("ROON_PATH_FROM", "").rstrip("/")
    dst = os.environ.get("ROON_PATH_TO", "").rstrip("/")
    if src and dst and (path == src or path.startswith(src + "/")):
        return dst + path[len(src):]
    return path


def build_m3u8(name: str, tracks: list[dict[str, Any]], folder: str) -> tuple[str, int]:
    """M3U8 text for tracks ({"file", "artist", "title", "duration_ms"}); returns (text, tracks written)."""
    lines = ["#EXTM3U", f"#PLAYLIST:{name}"]
    written = 0
    for t in tracks:
        file = t.get("file")
        if not file:
            continue
        file = _map_path(file)
        # Plex paths are POSIX on the hosts we care about; keep them POSIX regardless of where we run.
        rel = posixpath.relpath(file, folder) if file.startswith("/") and folder.startswith("/") else file
        seconds = int((t.get("duration_ms") or 0) / 1000)
        lines.append(f"#EXTINF:{seconds},{t.get('artist') or ''} - {t.get('title') or ''}")
        lines.append(rel)
        written += 1
    return "\n".join(lines) + "\n", written


def write_playlist(name: str, tracks: list[dict[str, Any]]) -> dict[str, Any]:
    """Write the playlist for Roon. Returns {"written": bool, "path"/"error", "tracks"}."""
    folder = playlist_dir()
    if not folder:
        return {"written": False, "error": "ROON_PLAYLIST_DIR is not set"}
    try:
        text, count = build_m3u8(name, tracks, folder)
        if not count:
            logger.warning("Roon playlist '%s' not written: no track file paths", name)
            return {"written": False, "error": "no track file paths available"}
        target = Path(folder) / f"{safe_filename(name)}.m3u8"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
        logger.info("Roon playlist written: %s (%d tracks)", target, count)
        return {"written": True, "path": str(target), "tracks": count}
    except OSError as e:
        logger.warning("Writing Roon playlist '%s' failed: %s", name, e)
        return {"written": False, "error": str(e)}


def _path_for(name: str) -> Path | None:
    folder = playlist_dir()
    return Path(folder) / f"{safe_filename(name)}.m3u8" if folder else None


def rename_playlist(old: str, new: str) -> bool:
    """Rename the Roon file with the playlist (Roon sees a new playlist and drops the old one)."""
    src, dst = _path_for(old), _path_for(new)
    if not src or not dst or src == dst or not src.exists():
        return False
    try:
        os.replace(src, dst)
        return True
    except OSError as e:
        logger.warning("Renaming Roon playlist '%s' failed: %s", old, e)
        return False


def delete_playlist(name: str) -> bool:
    path = _path_for(name)
    if not path or not path.exists():
        return False
    try:
        path.unlink()
        return True
    except OSError as e:
        logger.warning("Deleting Roon playlist '%s' failed: %s", name, e)
        return False


def tracks_from_plex_playlist(playlist: Any) -> list[dict[str, Any]]:
    """Track dicts from a python-plexapi Playlist, in playlist order."""
    tracks = []
    for item in playlist.items():
        file = None
        try:
            file = item.media[0].parts[0].file
        except (AttributeError, IndexError):
            pass
        tracks.append({
            "file": file,
            "artist": getattr(item, "originalTitle", None) or getattr(item, "grandparentTitle", ""),
            "title": getattr(item, "title", ""),
            "duration_ms": getattr(item, "duration", 0) or 0,
        })
    return tracks


def export_plex_playlist(playlist: Any) -> dict[str, Any] | None:
    """Mirror a Plex playlist to Roon. None when the export is off."""
    if not is_enabled():
        return None
    try:
        return write_playlist(playlist.title, tracks_from_plex_playlist(playlist))
    except Exception as e:  # never let Roon break a Plex save
        logger.warning("Roon export of '%s' failed: %s", getattr(playlist, "title", "?"), e)
        return {"written": False, "error": str(e)}


def status() -> dict[str, Any]:
    """For Settings and health checks."""
    folder = playlist_dir()
    if not folder:
        return {"enabled": False}
    path = Path(folder)
    return {
        "enabled": True,
        "folder": folder,
        "writable": path.is_dir() and os.access(path, os.W_OK),
        "playlists": len(list(path.glob("*.m3u8"))) if path.is_dir() else 0,
    }
