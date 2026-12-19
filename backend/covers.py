"""Fork addition: a cover for a generated playlist, made of its own album art.

After a refresh Plex' automatic collage often falls back to a plain colour. This builds a 2x2 grid of the
first four different albums in the playlist, with the moment ("Zaterdagavond") or the playlist name on a
dark band, and uploads it as the playlist's poster.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from typing import Any

from backend import library_cache

logger = logging.getLogger(__name__)

SIZE = 600


def _album_keys(rating_keys: list[str], want: int = 4) -> list[str]:
    conn = library_cache.ensure_db_initialized()
    try:
        out: list[str] = []
        for key in rating_keys:
            row = conn.execute("SELECT parent_rating_key FROM tracks WHERE rating_key = ?", (key,)).fetchone()
            album = row[0] if row else None
            if album and album not in out:
                out.append(album)
            if len(out) >= want * 2:  # a few spare in case an album has no art
                break
        return out
    finally:
        conn.close()


def _font(size: int):
    from PIL import ImageFont

    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def render(images: list[bytes], title: str, subtitle: str = "") -> bytes:
    """PNG bytes: art in a grid (1 or 4 tiles) with the title on a band at the bottom."""
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (SIZE, SIZE), (30, 30, 36))
    tiles = []
    for raw in images:
        try:
            tiles.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        except Exception:
            continue
    if len(tiles) >= 4:
        half = SIZE // 2
        for i, tile in enumerate(tiles[:4]):
            canvas.paste(tile.resize((half, half)), ((i % 2) * half, (i // 2) * half))
    elif tiles:
        canvas.paste(tiles[0].resize((SIZE, SIZE)), (0, 0))

    band = Image.new("RGBA", (SIZE, 170), (0, 0, 0, 0))
    draw = ImageDraw.Draw(band)
    for y in range(170):  # fade from transparent to dark
        draw.line([(0, y), (SIZE, y)], fill=(0, 0, 0, int(200 * min(1.0, y / 90))))
    canvas.paste(band, (0, SIZE - 170), band)
    draw = ImageDraw.Draw(canvas)
    big = _font(54)
    while draw.textlength(title, font=big) > SIZE - 60 and big.size > 28:
        big = _font(big.size - 4)
    draw.text((30, SIZE - 100), title, font=big, fill=(255, 255, 255))
    if subtitle:
        draw.text((32, SIZE - 36), subtitle, font=_font(22), fill=(220, 220, 220))
    out = io.BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue()


def update(media_client: Any, playlist_id: str, rating_keys: list[str], title: str, subtitle: str = "") -> bool:
    """Make and upload the cover. False when the media server can't (not Plex) or there is no art."""
    if not hasattr(media_client, "album_art") or not hasattr(media_client, "upload_playlist_poster"):
        return False
    images = []
    for album in _album_keys(rating_keys):
        art = media_client.album_art(album)
        if art:
            images.append(art)
        if len(images) == 4:
            break
    if not images:
        return False
    png = render(images, title, subtitle)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(png)
        path = f.name
    try:
        media_client.upload_playlist_poster(playlist_id, path)
    finally:
        os.unlink(path)
    logger.info("Cover for playlist %s: '%s' (%d tiles)", playlist_id, title, len(images))
    return True
