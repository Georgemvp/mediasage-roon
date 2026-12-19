#!/usr/bin/env python3
"""Second opinion on tempo and key for the whole Plex music library, with Essentia (fork addition).

The RoonSage Analyzer's key detection (plain Krumhansl chroma, no tuning, no confidence) often confuses major
and minor, and its tempo sometimes lands on half or double time. This measures every track again with
Essentia (RhythmExtractor2013 multifeature + KeyExtractor 'bgate', which report a confidence) on a 90-second
window, plus loudness-independent energy cues (danceability, onset rate, dynamic complexity, spectral
centroid and flux) so tracks without a CLAP vector get an energy too, and stores the result per Plex rating key. MediaSage reconciles the sources on import
(backend/audio.py: reconcile_bpm / reconcile_key).

Runs on the Mac itself (the files and Plex are there), resumable, at low priority:

    PLEX_TOKEN=... .venv-analyse/bin/python tools/verify_analysis.py [--workers 3] [--limit N] [--only-new]

Needs `pip install essentia numpy` in a separate venv (.venv-analyse). Output: data/analysis-check.db
(override with --out). Section 8 is the music library (--section).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
ALIASES = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}
# Camelot numbers for major (B) and minor (A) keys by pitch class
CAMELOT_MAJOR = {0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7}
CAMELOT_MINOR = {9: 8, 4: 9, 11: 10, 6: 11, 1: 12, 8: 1, 3: 2, 10: 3, 5: 4, 0: 5, 7: 6, 2: 7}

WINDOW_START, WINDOW_END = 30.0, 120.0  # 90 s: decoding dominates the time, a longer window gives a surer key
BATCH = 400


def camelot(key: str, scale: str) -> str | None:
    key = ALIASES.get(key, key)
    if key not in NOTES:
        return None
    pc = NOTES.index(key)
    return f"{CAMELOT_MAJOR[pc]}B" if scale == "major" else f"{CAMELOT_MINOR[pc]}A"


def plex_tracks(base: str, token: str, section: int) -> list[tuple[str, str]]:
    """(rating_key, file path) of every track in the section, in pages."""
    out, start, size = [], 0, 5000
    while True:
        q = urllib.parse.urlencode({"type": 10, "X-Plex-Container-Start": start, "X-Plex-Container-Size": size})
        req = urllib.request.Request(f"{base}/library/sections/{section}/all?{q}",
                                     headers={"X-Plex-Token": token, "Accept": "application/json"})
        mc = json.load(urllib.request.urlopen(req, timeout=120))["MediaContainer"]
        for m in mc.get("Metadata") or []:
            try:
                out.append((str(m["ratingKey"]), m["Media"][0]["Part"][0]["file"]))
            except (KeyError, IndexError):
                pass
        start += size
        if start >= mc.get("totalSize", 0):
            return out


def mean(xs: list) -> float | None:
    return round(float(sum(xs) / len(xs)), 4) if xs else None


def measure(job: tuple[str, str]) -> tuple:
    rating_key, path = job
    try:
        import essentia
        import essentia.standard as es

        essentia.log.warningActive = False
        essentia.log.infoActive = False
        audio = es.EasyLoader(filename=path, sampleRate=44100, startTime=WINDOW_START, endTime=WINDOW_END)()
        if len(audio) < 44100 * 20:  # short track: take it all
            audio = es.MonoLoader(filename=path, sampleRate=44100)()
        bpm, _beats, conf, _, _ = es.RhythmExtractor2013(method="multifeature")(audio)
        key, scale, strength = es.KeyExtractor(profileType="bgate")(audio)
        dance, _ = es.Danceability()(audio)
        _, onset_rate = es.OnsetRate()(audio)
        dyn, _ = es.DynamicComplexity()(audio)
        win, spec, cen, flux = es.Windowing(type="hann"), es.Spectrum(), es.Centroid(range=22050), es.Flux()
        cents, fluxes = [], []
        for frame in es.FrameGenerator(audio, frameSize=2048, hopSize=1024):
            sp = spec(win(frame))
            cents.append(cen(sp))
            fluxes.append(flux(sp))
        return (rating_key, path, round(float(bpm), 1), round(float(conf), 2), key, scale, round(float(strength), 3),
                camelot(key, scale), round(float(dance), 3), round(float(onset_rate), 3), round(float(dyn), 3),
                mean(cents), mean(fluxes), time.time(), None)
    except Exception as e:  # unreadable or vanished file
        return (rating_key, path, *([None] * 11), time.time(), str(e)[:200])


def run_batch(jobs: list[tuple[str, str]], workers: int) -> list[tuple]:
    """Measure a batch in a fresh pool. A file that crashes Essentia (it happens) breaks the pool: then each
    unfinished job runs alone, so only the culprit is marked as an error."""
    results: dict[str, tuple] = {}
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(measure, job): job for job in jobs}
            for fut in as_completed(futures):
                results[futures[fut][0]] = fut.result()
    except BrokenProcessPool:
        for job in jobs:
            if job[0] in results:
                continue
            try:
                with ProcessPoolExecutor(max_workers=1) as single:
                    results[job[0]] = single.submit(measure, job).result()
            except BrokenProcessPool:
                results[job[0]] = (job[0], job[1], *([None] * 11), time.time(), "crashed Essentia")
    return list(results.values())


def publish(conn: sqlite3.Connection, out: Path) -> None:
    """A consistent copy for MediaSage (in a container: it must not read a file that is being written)."""
    tmp = out.with_suffix(".snapshot.tmp")
    dst = sqlite3.connect(tmp)
    conn.backup(dst)
    dst.close()
    os.replace(tmp, out.with_suffix(".snapshot.db"))


def open_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=60)
    conn.execute("PRAGMA journal_mode=DELETE")  # read from a container too: no WAL across the VM boundary
    conn.execute("""CREATE TABLE IF NOT EXISTS checks (
        rating_key TEXT PRIMARY KEY, path TEXT, bpm REAL, bpm_conf REAL, key TEXT, scale TEXT,
        key_strength REAL, camelot TEXT, dance REAL, onset_rate REAL, dyn_complexity REAL, centroid REAL,
        flux REAL, analysed_at REAL, error TEXT)""")
    return conn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "analysis-check.db"))
    ap.add_argument("--plex", default=os.environ.get("PLEX_HOST_URL", "http://127.0.0.1:32400"))
    ap.add_argument("--section", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--first", default="", help="comma-separated rating keys to measure first")
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args()
    token = os.environ.get("PLEX_TOKEN")
    if not token:
        print("PLEX_TOKEN is not set", file=sys.stderr)
        return 1
    os.nice(10)
    conn = open_db(Path(args.out))
    done = {rk: p for rk, p, err in conn.execute("SELECT rating_key, path, error FROM checks")
            if err is None or not args.retry_errors}
    tracks = plex_tracks(args.plex, token, args.section)
    # New tracks, and tracks whose file moved (re-encoded or replaced) since they were measured
    todo = [(rk, p) for rk, p in tracks if done.get(rk) != p]
    # Folder by folder: the music is on a spinning disk, where random order costs a seek per file
    first = set(filter(None, args.first.split(",")))
    todo.sort(key=lambda t: (t[0] not in first, t[1]))
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(tracks)} tracks in Plex, {len(done)} measured, {len(todo)} to do", flush=True)
    started, n = time.time(), 0
    for i in range(0, len(todo), BATCH):
        batch = run_batch(todo[i : i + BATCH], args.workers)
        conn.executemany(f"INSERT OR REPLACE INTO checks VALUES ({','.join('?' * 15)})", batch)
        conn.commit()
        n += len(batch)
        rate = n / (time.time() - started)
        print(f"{n}/{len(todo)} ({rate:.1f}/s, ~{(len(todo) - n) / rate / 3600:.1f} h left, "
              f"{sum(1 for b in batch if b[-1])} errors in this batch)", flush=True)
        if (i // BATCH) % 25 == 0:  # ~2,5 u; elke momentopname zet een klankimport in gang
            publish(conn, Path(args.out))
    publish(conn, Path(args.out))
    print(f"done: {n} measured in {(time.time() - started) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
