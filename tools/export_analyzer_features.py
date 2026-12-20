#!/usr/bin/env python3
"""Export the RoonSage Analyzer's per-track audio analysis to a slim SQLite file for MediaSage.

    python3 tools/export_analyzer_features.py SOURCE.db ~/mediasage-docker/data/analyzer-features.db

SOURCE is the analyzer's `analyzer.db` (or a recovered copy). The output keeps only what MediaSage
uses: identity (artist/title/album/duration), BPM + confidence, Camelot key, arousal, RMS, Deezer's BPM,
the MusicBrainz recording id, valence,
danceability, acousticness, instrumentalness, loudness, popularity, descriptive CLAP tags, the
analyzer's mood scores, and the CLAP audio embedding (512 float32). Standard library only.
MediaSage (backend/audio.py) matches these rows to Plex tracks by artist + title.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys

EMBEDDING_MODEL = "clap-larger_clap_music_and_speech-v3"  # the v2 vectors live in another space

# CLAP zero-shot tags that describe sound or feeling; genre and set-position tags are left out
DESCRIPTIVE = {
    "acoustic", "aggressive", "ambient", "anthemic", "atmospheric", "ballad", "bittersweet", "bouncy",
    "breezy", "calm", "chill", "cinematic", "contemplative", "dark", "dreamy", "driving", "dynamic",
    "early-morning", "emotional", "energetic", "epic", "ethereal", "feel-good", "focus", "fun", "funky",
    "gentle", "golden hour", "groovy", "heavy", "high energy", "high-energy", "hypnotic", "intense",
    "intimate", "introspective", "melancholic", "mellow", "melodic", "midnight", "minimal", "nostalgic",
    "organic", "positive", "powerful", "psychedelic", "rhythmic", "romantic", "slow-dance", "soft energy",
    "soft-energy", "soulful", "summer", "textural", "travel", "tropical", "upbeat", "uplifting", "warm",
}


def tag_name(tag: str) -> str:
    return tag.replace("-", " ").strip().title()


def main(src: str, dst: str) -> None:
    # mode=ro, not immutable: the analyzer may be writing (WAL); run this on the same machine as the analyzer
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    d = sqlite3.connect(tmp)
    d.execute("""CREATE TABLE features (
        artist TEXT, title TEXT, album TEXT, duration REAL,
        bpm REAL, bpm_conf REAL, camelot TEXT,
        energy REAL, valence REAL, dance REAL, acoustic REAL, instrumental REAL,
        loudness REAL, popularity INTEGER, tags TEXT, moods TEXT, embedding BLOB,
        arousal REAL, rms REAL, deezer_bpm REAL, mbid TEXT, match_key TEXT, key_conf REAL, key_model TEXT)""")
    rows = 0
    have = {row[1] for row in s.execute("PRAGMA table_info(track_features)")}
    extra = ", ".join(c if c in have else f"NULL AS {c}" for c in ("deezer_bpm", "recording_mbid"))
    # Once the analyzer applies MediaSage's calibration it keeps its own measurement in native_*: read that, or
    # the reconciliation would count its own earlier answer as a second, agreeing source.
    native = {c: f"COALESCE(native_{c}, {c})" if f"native_{c}" in have else c
              for c in ("bpm", "bpm_confidence", "camelot")}
    # The analyzer's own key confidence/model, from under a calibration override when there is one.
    key_cols = {c: (f"CASE WHEN native_camelot IS NOT NULL THEN native_{c} ELSE {c} END" if f"native_{c}" in have
                    else c if c in have else "NULL") for c in ("key_confidence", "key_model")}
    for r in s.execute(f"""SELECT artist, title, album, duration, {native['bpm']}, {native['bpm_confidence']},
                                  {native['camelot']}, energy,
                                  attributes, loudness, popularity, tags, moods, embedding, embedding_model, {extra}, match_key,
                                  {key_cols['key_confidence']}, {key_cols['key_model']}
                           FROM track_features WHERE artist IS NOT NULL AND title IS NOT NULL"""):
        (artist, title, album, duration, bpm, conf, camelot, rms, attrs, loud, pop, tags, moods, emb, model,
         deezer_bpm, mbid, match_key, key_conf, key_model) = r
        a = json.loads(attrs) if attrs else {}
        arousal = a.get("arousal")
        # The analyzer's "energy" is the signal's RMS: it follows the mastering loudness (r = 0.98 with LUFS), not
        # how energetic the music is. MediaSage computes energy itself (backend/audio.py); arousal is the fallback.
        energy = arousal
        kept = sorted({tag_name(t) for t in (json.loads(tags) if tags else []) if t in DESCRIPTIVE})
        d.execute(f"INSERT INTO features VALUES ({','.join('?' * 24)})", (
            artist, title, album, duration, bpm, conf, camelot, energy,
            a.get("valence"), a.get("danceability"), a.get("acousticness"), a.get("instrumentalness"),
            loud, pop, json.dumps(kept) if kept else None, moods,
            emb if model == EMBEDDING_MODEL and emb and len(emb) == 2048 else None,
            arousal, rms, deezer_bpm if deezer_bpm and deezer_bpm > 0 else None, mbid or None, match_key,
            key_conf, key_model,
        ))
        rows += 1
    d.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    d.execute("INSERT INTO meta VALUES ('source', ?), ('rows', ?), ('embedding_model', ?)",
              (os.path.abspath(src), rows, EMBEDDING_MODEL))
    d.commit()
    d.close()
    os.replace(tmp, dst)
    print(f"{rows} tracks -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
