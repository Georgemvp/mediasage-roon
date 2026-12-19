"""Fork addition: Plex moods, mood-ranked candidates, novelty and sonic flow (backend/sonic.py)."""

import json
import random
from unittest.mock import MagicMock

import pytest

from backend import library_cache, sonic
from backend.models import Track


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")


def track(key: str, artist: str = "A") -> Track:
    return Track(rating_key=key, title=f"T{key}", artist=artist, album="X", duration_ms=1000)


class FakePlex:
    def __init__(self, moods: dict[str, list[str]], neighbours: dict[str, list[tuple[str, float]]] | None = None):
        self.moods = moods
        self.neighbours = neighbours or {}

    def get_mood_tags(self):
        return [(str(i), name) for i, name in enumerate(self.moods)]

    def get_mood_track_keys(self, mood_id):
        return self.moods[list(self.moods)[int(mood_id)]]

    def nearest(self, key, limit=500, max_distance=1.0):
        return self.neighbours.get(key, [])[:limit]


def test_sync_and_query_moods():
    result = sonic.sync_moods(FakePlex({"Warm": ["1", "2", "3"], "Mellow": ["2", "3"], "Rousing": ["9"]}))
    assert result["success"] and result["moods"] == 3 and result["tagged_tracks"] == 4
    assert sonic.has_moods()
    assert sonic.moods_for(["2", "9", "404"]) == {"2": ["Mellow", "Warm"], "9": ["Rousing"]}
    assert sonic.mood_vocabulary()[0] == ("Warm", 3)
    assert sonic.mood_scores(["Warm", "Mellow"]) == {"1": 1, "2": 2, "3": 2}
    assert not sonic.mood_sync_due()
    # A second sync replaces, not appends
    sonic.sync_moods(FakePlex({"Warm": ["1"]}))
    assert sonic.moods_for(["2"]) == {}


def test_sync_moods_needs_plex():
    assert sonic.sync_moods(object())["success"] is False
    assert sonic.mood_sync_due()


def test_choose_moods_keeps_only_vocabulary():
    llm = MagicMock()
    llm.parse_json_response.return_value = ["warm", "Cosy", "Mellow", "warm", 7]
    moods, response = sonic.choose_moods(llm, "rainy afternoon", [("Warm", 3), ("Mellow", 2)])
    assert moods == ["Warm", "Mellow"]
    assert response is llm.analyze.return_value
    assert "Warm, Mellow" in llm.analyze.call_args[0][0]


def test_choose_moods_failure_is_harmless():
    llm = MagicMock()
    llm.analyze.side_effect = RuntimeError("rate limit")
    assert sonic.choose_moods(llm, "x", [("Warm", 1)]) == ([], None)
    assert sonic.choose_moods(llm, "", [("Warm", 1)]) == ([], None)


def test_rank_pool_prefers_mood_matches_but_explores():
    pool = [track(str(i)) for i in range(1000)]
    scores = {str(i): 2 for i in range(100)}
    picked = sonic.rank_pool(pool, scores, 100, rng=random.Random(1))
    keys = {t.rating_key for t in picked}
    assert len(picked) == 100
    assert 75 <= len([k for k in keys if int(k) < 100]) < 90  # 25% exploration (may hit matches too)
    assert sonic.rank_pool(pool[:10], scores, 100, rng=random.Random(1)).__len__() == 10


def test_rank_pool_avoids_previous_run_while_enough_remain():
    pool = [track(str(i)) for i in range(300)]
    avoid = {str(i) for i in range(200)}
    picked = sonic.rank_pool(pool, {}, 50, avoid=avoid, rng=random.Random(2))
    assert not {t.rating_key for t in picked} & avoid
    # Too few fresh tracks left: keep the whole pool rather than starve the AI
    small = sonic.rank_pool(pool[:60], {}, 50, avoid={str(i) for i in range(40)}, rng=random.Random(2))
    assert len(small) == 50


def test_seed_neighbour_scores():
    plex = FakePlex({}, {"s": [("a", 0.0), ("b", 0.5)]})
    assert sonic.seed_neighbour_scores(plex, "s") == {"a": 3.0, "b": 2.0}
    assert sonic.seed_neighbour_scores(object(), "s") == {}


def test_order_by_flow_follows_sonic_then_moods():
    tracks = [track(k) for k in "abcd"]
    sonic_d = {("a", "c"): 0.1, ("c", "a"): 0.1}
    moods = {"a": ["Warm"], "b": ["Aggressive"], "c": ["Warm"], "d": ["Warm", "Mellow"]}
    ordered = [t.rating_key for t in sonic.order_by_flow(tracks, moods, sonic_d)]
    assert ordered == ["a", "c", "d", "b"]
    assert sonic.order_by_flow(tracks, {}, {}) == tracks


def test_sonic_distances_keeps_only_pairs_in_playlist():
    plex = FakePlex({}, {"a": [("b", 0.3), ("z", 0.1)], "b": [("a", 0.2)], "c": []})
    d = sonic.sonic_distances(plex, ["a", "b", "c"])
    assert d == {("a", "b"): 0.2, ("b", "a"): 0.2}


def test_describe_puts_wanted_moods_first():
    assert sonic.describe(["Aggressive", "Cold", "Warm"], ["Warm"], limit=2) == "Warm, Aggressive"
    assert sonic.describe([], ["Warm"]) == ""


def test_generator_uses_moods(monkeypatch):
    """With a mood cache, the AI gets a mood-ranked pool with mood tags, and the result flows."""
    from backend import generator

    sonic.sync_moods(FakePlex({"Warm": ["1", "2", "3"], "Aggressive": ["4"]}))
    cached = [
        {"rating_key": k, "title": f"T{k}", "artist": f"Artist {k}", "album": "X", "duration_ms": 1000,
         "year": 1990, "genres": []}
        for k in "1234"
    ]
    monkeypatch.setattr(library_cache, "has_cached_tracks", lambda: True)
    monkeypatch.setattr(library_cache, "get_tracks_by_filters", lambda **kw: cached)
    monkeypatch.setattr(library_cache, "save_result", lambda **kw: "r1")
    media = FakePlex({}, {})
    monkeypatch.setattr(generator, "get_current_media_client", lambda: media)

    llm = MagicMock()
    prompts = []

    def respond(prompt, system):
        prompts.append(prompt)
        return MagicMock(input_tokens=1, output_tokens=1, total_tokens=2, estimated_cost=lambda: 0.001)

    llm.analyze.side_effect = respond
    llm.generate.side_effect = respond
    llm.parse_json_response.side_effect = [
        ["Warm"],
        [{"artist": "Artist 1", "title": "T1"}, {"artist": "Artist 4", "title": "T4"},
         {"artist": "Artist 2", "title": "T2"}],
        {"title": "Cosy", "narrative": "n"},
    ]
    monkeypatch.setattr(generator, "get_llm_client", lambda: llm)
    monkeypatch.setattr(generator, "generate_narrative",
                        lambda sel, client, req, calls: ("Cosy", "n"))

    events = list(generator.generate_playlist_stream(prompt="rainy", genres=[], decades=[], track_count=3))
    selection_prompt = prompts[1]
    assert "Target moods (Plex sonic analysis): Warm" in selection_prompt
    assert "Artist 1 - T1 (X, 1990) [Warm]" in selection_prompt
    batches = [json.loads(e.split("data: ", 1)[1]) for e in events if e.startswith("event: tracks")]
    keys = [t["rating_key"] for b in batches for t in b["batch"]]
    # Mood flow keeps the two Warm tracks together
    assert keys == ["1", "2", "4"]


def test_scheduled_refresh_avoids_current_tracks(monkeypatch):
    from backend import scheduler
    from backend.models import GenerateRequest

    seen = {}

    def stream(**kwargs):
        seen.update(kwargs)
        yield 'event: tracks\ndata: {"batch": [{"rating_key": "9"}], "index": 0}\n\n'
        yield 'event: complete\ndata: {"estimated_cost": 0.01, "narrative": "n"}\n\n'

    monkeypatch.setattr(scheduler, "generate_playlist_stream", stream)
    keys, _, _, _ = scheduler._generate(GenerateRequest(prompt="x", genres=[], decades=[]), ["1", "2"])
    assert keys == ["9"] and seen["avoid_keys"] == ["1", "2"]


def test_song_key_ignores_versions():
    from backend.generator import song_key

    a = Track(rating_key="1", title="Glad Tidings (Alternate Version)", artist="Van Morrison", album="M", duration_ms=1)
    b = Track(rating_key="2", title="Glad Tidings (2013 Remaster)", artist="Van Morrison", album="M", duration_ms=1)
    c = Track(rating_key="3", title="Glad Tidings - Live", artist="Van Morrison, Band", album="M", duration_ms=1)
    d = Track(rating_key="4", title="Moondance", artist="Van Morrison", album="M", duration_ms=1)
    assert song_key(a) == song_key(b) == song_key(c) != song_key(d)


def test_flow_uses_shared_neighbours_before_moods():
    tracks = [track(k) for k in "abc"]
    moods = {"a": ["Warm"], "b": ["Warm"], "c": ["Cold"]}
    # b shares moods with a, but c shares sonic neighbours with a: sound beats mood tags
    hoods = {"a": {"x", "y", "z"}, "b": {"q"}, "c": {"x", "y", "w"}}
    assert [t.rating_key for t in sonic.order_by_flow(tracks, moods, {}, hoods)] == ["a", "c", "b"]
    assert sonic._distance("a", "c", moods, {}, hoods) < 1.5 <= sonic._distance("a", "b", moods, {}, hoods)
    assert sonic._distance("a", "b", {}, {}, {}) == 2.6


def test_sonic_map_returns_neighbourhoods():
    plex = FakePlex({}, {"a": [("b", 0.3), ("z", 0.1)], "b": [("a", 0.2)], "c": [("z", 0.4)]})
    d, hoods = sonic.sonic_map(plex, ["a", "b", "c"])
    assert d == {("a", "b"): 0.2, ("b", "a"): 0.2}
    assert hoods == {"a": {"b", "z"}, "b": {"a"}, "c": {"z"}}
