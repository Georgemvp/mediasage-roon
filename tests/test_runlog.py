"""Run logs: one JSON line per run, refresh, listening report and vote (fork addition)."""

import json
import subprocess
import sys
from pathlib import Path

from backend import runlog


def test_trace_writes_one_line_with_stages(tmp_path):
    t = runlog.Trace(source="schedule", schedule_id="s1")
    t.stage("pool", candidates=2000)
    t.stage("llm", input_tokens=100)
    t.finish("ok", cost=0.01, tracks=[{"rating_key": "1"}])
    t.finish("error", error="twice")  # ignored: a run is written once
    recs = runlog.read("runs")
    assert len(recs) == 1
    r = recs[0]
    assert r["run_id"] == t.run_id and r["outcome"] == "ok" and r["schedule_id"] == "s1"
    assert [s["stage"] for s in r["stages"]] == ["pool", "llm"]
    assert "took_s" in r["stages"][0] and "duration_s" in r


def test_error_has_traceback_and_read_filters():
    try:
        raise ValueError("boom")
    except ValueError as e:
        runlog.Trace(schedule_id="a").finish("error", error="boom", exc=e)
    runlog.Trace(schedule_id="b").finish("ok")
    assert runlog.read("runs", schedule_id="a")[0]["traceback"].strip().endswith("ValueError: boom")
    assert [r["schedule_id"] for r in runlog.read("runs")] == ["b", "a"]  # newest first
    assert runlog.read("runs", limit=1)[0]["schedule_id"] == "b"


def test_rotation(monkeypatch):
    monkeypatch.setattr(runlog, "MAX_BYTES", 200)
    for i in range(20):
        runlog.write("votes", {"i": i, "pad": "x" * 50})
    d = runlog.log_dir()
    assert (d / "votes.1.jsonl").exists()
    assert len(list(d.glob("votes*.jsonl"))) <= runlog.KEEP + 1


def test_analyse_joins_feedback_to_run(tmp_path):
    d = runlog.log_dir()
    t = runlog.Trace(schedule="Regen", request={"moment_daypart": "evening"})
    t.stage("flow", arc="wind_down", shape="wave", harmonic=3, clashing=1)
    t.stage("match", picks=4, matched=3, unmatched=1)
    t.finish("ok", cost=0.002, tracks=[{"rating_key": k, "energy": e, "bpm": b, **({"lb": True} if k == "3" else {})}
                                      for k, e, b in (("1", 0.3, 80), ("2", 0.6, 120), ("3", 0.9, 140))])
    runlog.write("feedback", {"run_id": t.run_id, "in_order": True, "heard_keys": ["1", "2"], "skipped_keys": ["3"]})
    tool = Path(__file__).resolve().parent.parent / "tools" / "analyse_runs.py"
    out = subprocess.run([sys.executable, str(tool), str(d), "--json"], capture_output=True, text=True, check=True)
    rep = json.loads(out.stdout)
    assert rep["feedback_joined"] == 1
    assert rep["skips"]["energy"]["very high"] == {"n": 1, "skipped": 1, "rate": 1.0, "enough": False}
    assert rep["skips"]["arc"]["wind_down"]["n"] == 3 and rep["skips"]["arc"]["wind_down"]["skipped"] == 1
    assert rep["skips"]["shape"]["wave"]["n"] == 3
    assert rep["skips"]["listenbrainz"]["recommended"]["skipped"] == 1
    assert rep["findings"] == []          # far too little data to conclude anything
    assert rep["schedules"]["Regen"]["unmatched_pct"] == 25


def test_findings_need_enough_data_and_a_real_difference():
    from backend import run_insights

    skips = {"position": {
        "start": {"n": 60, "skipped": 6, "rate": 0.1, "enough": True},
        "middle": {"n": 60, "skipped": 7, "rate": 0.12, "enough": True},
        "end": {"n": 60, "skipped": 27, "rate": 0.45, "enough": True},
    }, "tempo": {"<85": {"n": 5, "skipped": 5, "rate": 1.0, "enough": False},
                 "85-110": {"n": 100, "skipped": 20, "rate": 0.2, "enough": True}}}
    f = run_insights.findings(skips)
    assert [(x["dimension"], x["group"]) for x in f][0] == ("position", "end")
    assert all(x["group"] != "<85" for x in f)                 # 5 plays: not enough
    assert "vaker" in run_insights.finding_text(f[0])
    assert f[0]["text"] == run_insights.finding_text(f[0])
