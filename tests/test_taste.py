"""The taste model learned from listens (backend/taste.py), on made-up sound vectors."""
from collections import Counter

import numpy as np
import pytest

from backend import audio, library_cache, taste

N = 3000


@pytest.fixture(autouse=True)
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    rng = np.random.default_rng(0)
    reduced = rng.normal(size=(N, 8)).astype(np.float32)
    reduced[0:300, 0] += 3          # corner A: the sound you play during the day
    reduced[300:600, 1] += 3        # corner B: the sound you play in the evening
    keys = [f"k{i}" for i in range(N)]
    index = {k: i for i, k in enumerate(keys)}
    monkeypatch.setattr(audio, "_emb_cache", {"reduced": reduced})
    monkeypatch.setattr(audio, "_reduced", lambda: reduced)
    monkeypatch.setattr(audio, "_embeddings", lambda: (keys, None, index, None))
    monkeypatch.setattr(taste, "MIN_POSITIVES", 50)
    monkeypatch.setattr(taste, "DAYPART_MIN", 50)
    taste._model.clear()
    yield


def listens(monkeypatch, before, after, before_parts=None, after_parts=None, skipped=(), count=1):
    """before: played before the held-out days; after: played in them (per daypart when given)."""
    monkeypatch.setattr(taste, "_examples", lambda until=None: (
        Counter(before) if until else Counter(before) + Counter(after), set(skipped),
        before_parts or {"middag": Counter(before)}))
    monkeypatch.setattr(taste, "_examples_between", lambda since: (
        Counter(after), set(), after_parts or {"middag": Counter(after)}))
    monkeypatch.setattr(taste, "_listen_count", lambda: count)


def test_learns_the_sound_you_play_and_checks_itself(monkeypatch):
    listens(monkeypatch, [f"k{i}" for i in range(0, 200)], [f"k{i}" for i in range(200, 260)])
    bonus, info = taste.bonuses()
    assert info["taste_model"] == "clap-logistic" and info["taste_auc"] > 0.9 and info["taste_auc_new"] > 0.9
    best = sorted(bonus, key=bonus.get, reverse=True)[:100]
    assert sum(int(k[1:]) < 300 for k in best) >= 90                  # the top is corner A
    assert max(bonus.values()) == pytest.approx(taste.BONUS)
    status = taste.status()
    assert status["trained"] and status["positives"] == 260 and status["auc"] == info["taste_auc"]


def test_too_few_listens_gives_no_bonus(monkeypatch):
    listens(monkeypatch, ["k1", "k2"], ["k3"])
    bonus, info = taste.bonuses()
    assert bonus == {} and info["taste_model"] == "too few listens"
    assert taste.status() == {"trained": False}


def test_a_daypart_model_joins_only_where_it_predicts_better(monkeypatch):
    day, evening = [f"k{i}" for i in range(0, 200)], [f"k{i}" for i in range(300, 420)]
    listens(monkeypatch, day + evening, [f"k{i}" for i in range(200, 240)] + [f"k{i}" for i in range(420, 460)],
            before_parts={"middag": Counter(day), "avond": Counter(evening)},
            after_parts={"middag": Counter(f"k{i}" for i in range(200, 240)),
                         "avond": Counter(f"k{i}" for i in range(420, 460))})
    _, info = taste.bonuses("avond")
    assert "avond" in info["taste_dayparts"] and info.get("taste_daypart") == "avond"
    evening_bonus, _ = taste.bonuses("avond")
    top = sorted(evening_bonus, key=evening_bonus.get, reverse=True)[:100]
    assert sum(300 <= int(k[1:]) < 600 for k in top) >= 80             # in the evening: corner B first
    _, info = taste.bonuses("ochtend")
    assert "taste_daypart" not in info


def test_skipped_tracks_count_as_no(monkeypatch):
    played, held = [f"k{i}" for i in range(0, 200)], [f"k{i}" for i in range(200, 230)]
    skipped = [f"k{i}" for i in range(300, 340)]           # a sound you skip (corner B); per track listening.feedback() counts too
    listens(monkeypatch, played, held)
    without, _ = taste.bonuses()
    taste._model.clear()
    listens(monkeypatch, played, held, skipped=skipped, count=2)
    with_skips, _ = taste.bonuses()
    mean = lambda b: np.mean([b.get(k, 0) for k in skipped])   # noqa: E731
    assert mean(with_skips) < mean(without)


def test_retrains_only_on_new_listens(monkeypatch):
    listens(monkeypatch, [f"k{i}" for i in range(0, 200)], [f"k{i}" for i in range(200, 230)], count=10)
    calls = []
    real = taste.train
    monkeypatch.setattr(taste, "train", lambda now=None: calls.append(now) or real(now))
    taste.model(now=1_000_000)
    taste.model(now=1_000_000 + taste.RETRAIN_S + 1)       # old, but no new listens: keep
    assert len(calls) == 1
    monkeypatch.setattr(taste, "_listen_count", lambda: 11)
    taste.model(now=1_000_000 + 60)                         # new listens, but trained a minute ago: keep
    assert len(calls) == 1
    taste.model(now=1_000_000 + taste.RETRAIN_S + 1)
    assert len(calls) == 2


def test_status_shows_the_trend(monkeypatch):
    conn = taste._conn()
    conn.executemany("INSERT INTO taste_history VALUES (?, ?, ?, ?, ?)",
                     [(1_000_000.0, 1500, 0.72, 0.68, "{}"), (1_000_000.0 + 7 * 86400, 1600, 0.75, 0.71, '{"used": ["avond"]}')])
    conn.commit()
    conn.close()
    s = taste.status()
    assert (s["auc"], s["auc_week_ago"], s["dayparts"], len(s["history"])) == (0.75, 0.72, ["avond"], 2)


def test_plex_times_are_read_both_ways():
    assert taste._when("1797852740") == 1797852740.0
    assert taste._when("2026-12-21T10:00:00+00:00") == pytest.approx(1797847200.0)
    assert taste._when(None) is None and taste._when("gisteren") is None
