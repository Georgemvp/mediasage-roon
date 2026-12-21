"""Fork addition: audio analyzer features (backend/audio.py) and their use in flow ordering."""

import json
import sqlite3
import struct

import pytest

from backend import audio, library_cache, sonic
from backend.models import Track


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("AUDIO_FEATURES_DB", str(tmp_path / "features.db"))
    audio._emb_cache.clear()
    yield
    audio._emb_cache.clear()


def vec(*head: float) -> bytes:
    v = list(head) + [0.0] * (512 - len(head))
    return struct.pack("<512f", *v)


def make_source(path, rows):
    c = sqlite3.connect(path)
    c.execute("""CREATE TABLE features (artist TEXT, title TEXT, album TEXT, duration REAL, bpm REAL, bpm_conf REAL,
        camelot TEXT, energy REAL, valence REAL, dance REAL, acoustic REAL, instrumental REAL, loudness REAL,
        popularity INTEGER, tags TEXT, moods TEXT, embedding BLOB)""")
    for r in rows:
        c.execute("INSERT INTO features VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", r)
    c.commit()
    c.close()


def library(*tracks):
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album, duration_ms) VALUES (?,?,?,?,?)", tracks)
    conn.commit()
    conn.close()


def row(artist, title, album="Alb", duration=200.0, bpm=120.0, conf=0.8, camelot="8A", energy=0.5,
        valence=0.5, tags=None, moods=None, emb=None):
    return (artist, title, album, duration, bpm, conf, camelot, energy, valence, 0.5, 0.2, 0.1, -9.0, 10,
            json.dumps(tags) if tags else None, json.dumps(moods) if moods else None, emb)


def test_normalisation_matches_versions_and_featured_artists():
    assert audio.norm_title("Song (2011 Remaster)") == audio.norm_title("Song - Remastered") == "song"
    assert audio.primary_artist("Daft Punk feat. Pharrell") == "daftpunk"


def test_import_matches_by_artist_and_title(tmp_path):
    make_source(tmp_path / "features.db", [
        row("Air", "La Femme d'Argent", tags=["Dreamy"], moods={"relaxed": 0.8, "party": 0.1}, emb=vec(1.0)),
        row("Air", "Sexy Boy (Remastered)", album="Moon Safari", emb=vec(0.0, 1.0)),
        row("Air", "Sexy Boy", album="Live", duration=400),
        row("Nobody", "Unknown"),
    ])
    library(("1", "La Femme d'Argent", "Air", "Moon Safari", 427000),
            ("2", "Sexy Boy", "Air", "Moon Safari", 298000),
            ("3", "Not analysed", "Air", "Moon Safari", 100000))
    result = audio.import_features()
    assert result["success"] and result["matched"] == 2 and result["embedded"] == 2
    feats = audio.features_for(["1", "2", "3"])
    assert set(feats) == {"1", "2"}
    # The album match wins over the live version
    assert feats["2"]["bpm"] == 120.0
    assert sonic.moods_for(["1"])["1"] == ["Dreamy", "Relaxed"]
    # Unchanged file and library: skipped
    assert audio.import_features()["skipped"]


def test_similarity_scores_favour_tracks_near_the_seeds(tmp_path):
    make_source(tmp_path / "features.db", [
        row("A", "One", emb=vec(1.0, 0.1)), row("A", "Two", emb=vec(1.0, 0.0)),
        row("A", "Three", emb=vec(0.9, 0.2)), row("A", "Far", emb=vec(0.0, 0.0, 1.0)),
    ])
    library(("1", "One", "A", "Alb", 200000), ("2", "Two", "A", "Alb", 200000),
            ("3", "Three", "A", "Alb", 200000), ("4", "Far", "A", "Alb", 200000))
    audio.import_features()
    scores = audio.similarity_scores(["1", "2"], top=3)
    assert set(scores) == {"1", "2", "3"}
    assert "4" not in scores
    dist = audio.embedding_distances(["1", "2", "4"])
    assert dist[("1", "2")] < dist[("1", "4")]


def test_camelot_and_tempo():
    assert audio.camelot_steps("8A", "8A") == 0
    assert audio.camelot_steps("8A", "9A") == 1
    assert audio.camelot_steps("8A", "8B") == 1
    assert audio.camelot_steps("12A", "1A") == 1
    assert audio.camelot_steps("8A", "2B") == 7
    assert audio.camelot_steps(None, "8A") is None
    a, b = {"bpm": 120, "bpm_conf": 0.9}, {"bpm": 60, "bpm_conf": 0.9}
    assert audio.tempo_jump(a, b) == pytest.approx(0, abs=1e-9)  # half time grooves along
    assert audio.tempo_jump(a, {"bpm": 150, "bpm_conf": 0.9}) > 0.2
    assert audio.tempo_jump(a, {"bpm": 150, "bpm_conf": 0.1}) is None


def test_transition_penalty_prefers_smooth_steps():
    base = {"bpm": 120, "bpm_conf": 0.9, "camelot": "8A", "energy": 0.5}
    smooth = {"bpm": 122, "bpm_conf": 0.9, "camelot": "9A", "energy": 0.55}
    rough = {"bpm": 160, "bpm_conf": 0.9, "camelot": "2B", "energy": 0.95}
    assert audio.transition_penalty(base, smooth) < 0.05
    assert audio.transition_penalty(base, rough) > 0.6
    assert audio.transition_penalty(base, None) == 0


def test_arcs():
    assert audio.arc_for("auto", "nacht") == "wind_down"
    assert audio.arc_for("auto", None) is None
    assert audio.arc_for("none", "ochtend") is None
    assert audio.arc_for("high", None) == "high"
    assert audio.arc_target("build", 0) < audio.arc_target("build", 1)
    assert audio.arc_target("wind_down", 0) > audio.arc_target("wind_down", 1)
    assert audio.arc_target("peak", 0.65) == pytest.approx(1.0)


def t(key):
    return Track(rating_key=key, title=key, artist=key, album="X", duration_ms=1000)


def test_flow_follows_the_energy_arc():
    tracks = [t(str(i)) for i in range(6)]
    energies = {"0": 0.9, "1": 0.1, "2": 0.5, "3": 0.3, "4": 0.7, "5": 0.6}
    feats = {k: {"energy": e} for k, e in energies.items()}
    up = sonic.order_by_flow(tracks, {}, feats=feats, arc="build")
    assert [x.rating_key for x in up][0] == "1" and up[-1].rating_key == "0"
    down = sonic.order_by_flow(tracks, {}, feats=feats, arc="wind_down")
    assert down[0].rating_key in {"0", "4"} and down[-1].rating_key == "1"


def test_flow_uses_sound_vectors_when_plex_knows_nothing():
    tracks = [t("a"), t("b"), t("c")]
    emb = {("a", "b"): 1.4, ("b", "a"): 1.4, ("a", "c"): 0.3, ("c", "a"): 0.3, ("b", "c"): 1.0, ("c", "b"): 1.0}
    ordered = sonic.order_by_flow(tracks, {}, emb=emb)
    assert [x.rating_key for x in ordered] == ["a", "c", "b"]


def test_describe():
    assert audio.describe({"bpm": 96.4, "bpm_conf": 0.8, "energy": 0.3, "valence": 0.8}) == "96 bpm, low energy, bright"
    assert audio.describe({"bpm": 96, "bpm_conf": 0.1, "energy": 0.6, "valence": 0.5}) == "mid energy"
    assert audio.describe(None) == ""


def test_wave_zigzags_around_the_arc():
    assert audio.wave_target("steady", 0.5, 0, 0.0) == audio.arc_target("steady", 0.5)
    assert audio.wave_target("steady", 0.5, 1, 0.12) > audio.arc_target("steady", 0.5)
    assert audio.wave_target("steady", 0.5, 2, 0.12) < audio.arc_target("steady", 0.5)
    assert 0.0 <= audio.wave_target("build", 0.0, 0, 0.5) and audio.wave_target("build", 1.0, 1, 0.5) <= 1.0


def test_wave_ordering_alternates_energy():
    tracks = [t(str(i)) for i in range(8)]
    feats = {str(i): {"energy": i / 7} for i in range(8)}
    smooth = [feats[x.rating_key]["energy"] for x in sonic.order_by_flow(tracks, {}, feats=feats, arc="steady")]
    wavy = [feats[x.rating_key]["energy"] for x in sonic.order_by_flow(tracks, {}, feats=feats, arc="steady", wave=0.3)]

    def turns(line):
        d = [b - a for a, b in zip(line, line[1:])]
        return sum(1 for x, y in zip(d, d[1:]) if x * y < 0)
    assert turns(wavy) > turns(smooth)
