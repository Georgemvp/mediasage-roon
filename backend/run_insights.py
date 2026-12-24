#!/usr/bin/env python3
"""Summarise the run logs (data/logs/*.jsonl, see backend/runlog.py) to see what to tune next (fork addition).

    python3 tools/analyse_runs.py [LOG_DIR] [--days 30] [--json]      (or GET /api/insights)

Reports per schedule: runs, failures, duration per stage, cost, how many AI picks did not match the library;
and, joined with the listening reports of the same run_id: which picks were skipped, by position in the
playlist, energy, tempo, energy arc and moment. Stdlib only, so it runs on the host as well as in the container.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


def load(d: Path, kind: str, since: datetime) -> list[dict]:
    out = []
    for path in sorted(d.glob(f"{kind}*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                try:
                    if datetime.fromisoformat(rec.get("at", "")) < since:
                        continue
                except ValueError:
                    pass
                out.append(rec)
    return out


def _bucket(value, edges, labels):
    if value is None:
        return "unknown"
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


MIN_N = 20      # below this a skip rate says nothing


def _rate(c: Counter) -> dict:
    total = c["heard"] + c["skipped"]
    return {"n": total, "skipped": c["skipped"],
            "rate": round(c["skipped"] / total, 3) if total else None, "enough": total >= MIN_N}


def _rate_text(r: dict) -> str:
    if not r["n"]:
        return "no data"
    text = f"{r['skipped']}/{r['n']} skipped ({round(100 * r['rate'])}%)"
    return text if r["enough"] else text + f" - too little data (< {MIN_N})"


def findings(skips: dict[str, dict[str, dict]]) -> list[dict]:
    """Groups whose skip rate differs clearly from the rest (two-proportion z-test, |z| >= 2, enough data)."""
    out = []
    for dim, rows in skips.items():
        if dim == "schedule":
            continue
        total_n = sum(r["n"] for r in rows.values())
        total_s = sum(r["skipped"] for r in rows.values())
        for name, r in rows.items():
            rest_n, rest_s = total_n - r["n"], total_s - r["skipped"]
            if not r["enough"] or rest_n < MIN_N or name == "unknown":
                continue
            p1, p2 = r["skipped"] / r["n"], rest_s / rest_n
            pooled = total_s / total_n
            se = math.sqrt(pooled * (1 - pooled) * (1 / r["n"] + 1 / rest_n)) if 0 < pooled < 1 else 0
            if se and abs((p1 - p2) / se) >= 2:
                f = {"dimension": dim, "group": name, "skip_rate": round(p1, 3), "others": round(p2, 3),
                     "n": r["n"], "z": round((p1 - p2) / se, 1)}
                out.append({**f, "text": finding_text(f)})
    return sorted(out, key=lambda f: -abs(f["z"]))


GROUP_TEXT = {
    "position": {"start": "Het begin van een playlist", "middle": "Het midden van een playlist",
                 "end": "Het einde van een playlist"},
    "energy": {"low": "Rustige nummers", "mid": "Nummers met gemiddelde energie", "high": "Energieke nummers",
               "very high": "De meest energieke nummers"},
    "tempo": {"<85": "Langzame nummers (onder 85 bpm)", "85-110": "Nummers van 85 tot 110 bpm",
              "110-130": "Nummers van 110 tot 130 bpm", "130+": "Snelle nummers (boven 130 bpm)"},
    "arc": {"build": "Playlists die opbouwen", "peak": "Playlists die naar een piek gaan",
            "high": "Playlists met veel energie", "steady": "Gelijkmatige playlists",
            "wind_down": "Playlists die afbouwen", "none": "Playlists zonder energieboog"},
    "shape": {"wave": "Golvende energie", "smooth": "Vloeiende energie"},
    "listenbrainz": {"recommended": "Aanraders van ListenBrainz", "other": "Nummers zonder ListenBrainz-aanrader"},
    "taste": {"far": "Nummers verder van je smaak", "near": "Nummers dicht bij je smaak",
              "closest": "Nummers die het best bij je smaak passen"},
    "familiar": {"heard": "Nummers die je al kende", "artist": "Nieuwe nummers van bekende artiesten",
                 "new": "Nummers van nieuwe artiesten"},
}


def finding_text(f: dict) -> str:
    """Dutch one-liner for the weekly push and MacStatus."""
    group = str(f["group"])
    name = GROUP_TEXT.get(f["dimension"], {}).get(group) or group.capitalize()
    if f["dimension"] == "moment":
        name = "Playlists zonder dagdeel" if group == "none" else f"Playlists voor de {group}"
    return (f"{name} sla je {'vaker' if f['skip_rate'] > f['others'] else 'minder vaak'} over: "
            f"{round(100 * f['skip_rate'])}% tegen {round(100 * f['others'])}% bij de rest ({f['n']} nummers).")


def analyse(d: Path, days: int) -> dict:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    runs = load(d, "runs", since)
    refreshes = load(d, "refreshes", since)
    feedback = load(d, "feedback", since)
    votes = load(d, "votes", since)
    by_run = {r["run_id"]: r for r in runs if r.get("run_id")}

    schedules: dict[str, dict] = defaultdict(lambda: {"runs": 0, "errors": [], "durations": [], "costs": [],
                                                      "stages": defaultdict(list), "picks": 0, "unmatched": 0,
                                                      "candidates": [], "clashing": 0, "harmonic": 0})
    for r in runs:
        s = schedules[r.get("schedule") or r.get("source") or "?"]
        s["runs"] += 1
        if r.get("outcome") != "ok":
            s["errors"].append(r.get("error") or "?")
            continue
        s["durations"].append(r.get("duration_s") or 0)
        s["costs"].append(r.get("cost") or 0)
        for st in r.get("stages", []):
            s["stages"][st["stage"]].append(st.get("took_s") or 0)
            if st["stage"] == "match":
                s["picks"] += st.get("picks") or 0
                s["unmatched"] += st.get("unmatched") or 0
            elif st["stage"] == "pool":
                s["candidates"].append(st.get("candidates") or 0)
            elif st["stage"] == "flow":
                s["clashing"] += st.get("clashing") or 0
                s["harmonic"] += st.get("harmonic") or 0

    # Skips joined with the picks of the run that made them
    dims: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    joined = 0
    for fb in feedback:
        run = by_run.get(fb.get("run_id") or "")
        if not run or not fb.get("in_order", True):
            continue
        joined += 1
        heard, skipped = set(fb.get("heard_keys") or []), set(fb.get("skipped_keys") or [])
        tracks = run.get("tracks") or []
        flow = next((st for st in run.get("stages", []) if st["stage"] == "flow"), {})
        ctx = next((st for st in run.get("stages", []) if st["stage"] == "context"), {})
        for i, t in enumerate(tracks):
            key = t["rating_key"]
            if key not in heard and key not in skipped:
                continue
            what = "skipped" if key in skipped else "heard"
            third = ("start", "middle", "end")[min(2, 3 * i // max(1, len(tracks)))]
            dims["position"][third][what] += 1
            dims["energy"][_bucket(t.get("energy"), (0.35, 0.55, 0.75), ("low", "mid", "high", "very high"))][what] += 1
            dims["tempo"][_bucket(t.get("bpm"), (85, 110, 130), ("<85", "85-110", "110-130", "130+"))][what] += 1
            dims["arc"][str(flow.get("arc") or ctx.get("arc") or "none")][what] += 1
            dims["moment"][str(ctx.get("daypart") or (run.get("request") or {}).get("moment_daypart") or "none")][what] += 1
            dims["schedule"][str(run.get("schedule") or "?")][what] += 1
            if flow.get("shape"):
                dims["shape"][flow["shape"]][what] += 1
            dims["listenbrainz"]["recommended" if t.get("lb") else "other"][what] += 1
            # Does the taste model hold up? A track it rates high should be skipped less (backend/taste.py, balance.py)
            if t.get("taste") is not None:
                dims["taste"][_bucket(t["taste"], (0.7, 0.9, 2), ("far", "near", "closest"))][what] += 1
            if t.get("group"):
                dims["familiar"][t["group"]][what] += 1

    return {
        "days": days, "runs": len(runs), "refreshes": len(refreshes), "feedback": len(feedback),
        "feedback_joined": joined, "votes": Counter(v.get("vote") for v in votes),
        "schedules": {
            name: {
                "runs": s["runs"], "errors": Counter(s["errors"]).most_common(3),
                "duration_median_s": round(statistics.median(s["durations"]), 1) if s["durations"] else None,
                "stage_median_s": {k: round(statistics.median(v), 1) for k, v in s["stages"].items()},
                "cost_per_run": round(statistics.mean(s["costs"]), 4) if s["costs"] else None,
                "unmatched_pct": round(100 * s["unmatched"] / s["picks"]) if s["picks"] else None,
                "candidates_median": statistics.median(s["candidates"]) if s["candidates"] else None,
                "clashing_transitions": s["clashing"], "harmonic_transitions": s["harmonic"],
            }
            for name, s in schedules.items()
        },
        "skips": (skips := {dim: {k: _rate(c) for k, c in sorted(v.items())} for dim, v in dims.items()}),
        "findings": findings(skips),
        "slow_refreshes": [{"at": r["at"], "schedule": r.get("schedule"), "s": r.get("duration_s")}
                           for r in refreshes if (r.get("duration_s") or 0) > 300],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log_dir", nargs="?", default=str(Path(__file__).resolve().parent.parent / "data" / "logs"))
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    d = Path(args.log_dir)
    if not d.is_dir():
        print(f"No log directory at {d}", file=sys.stderr)
        return 1
    rep = analyse(d, args.days)
    if args.json:
        print(json.dumps(rep, indent=2, default=str))
        return 0
    print(f"Last {rep['days']} days: {rep['runs']} runs, {rep['refreshes']} refreshes, "
          f"{rep['feedback']} listening reports ({rep['feedback_joined']} matched to their run), votes {dict(rep['votes'])}")
    for name, s in rep["schedules"].items():
        print(f"\n== {name}: {s['runs']} runs, median {s['duration_median_s']}s, ${s['cost_per_run']}/run, "
              f"{s['unmatched_pct']}% of AI picks unmatched, ~{s['candidates_median']} candidates")
        print("   stages (median s): " + ", ".join(f"{k} {v}" for k, v in s["stage_median_s"].items()))
        print(f"   transitions: {s['harmonic_transitions']} harmonic, {s['clashing_transitions']} clashing")
        for err, n in s["errors"]:
            print(f"   error x{n}: {err[:120]}")
    for dim, rows in rep["skips"].items():
        print(f"\nSkips by {dim}:")
        for k, v in rows.items():
            print(f"   {k:<14} {_rate_text(v)}")
    print("\nClear differences (|z| >= 2):" if rep["findings"] else "\nNo clear differences yet.")
    for f in rep["findings"]:
        print(f"   {finding_text(f)}")
    for r in rep["slow_refreshes"]:
        print(f"\nSlow refresh: {r['schedule']} at {r['at']} took {r['s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
