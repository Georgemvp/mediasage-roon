"""Fork addition: reconciling tempo/key from several measurements, and the energy model (backend/audio.py)."""

import sqlite3
import struct

import numpy as np
import pytest

from backend import audio, library_cache


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    monkeypatch.setenv("AUDIO_FEATURES_DB", str(tmp_path / "features.db"))
    monkeypatch.setenv("AUDIO_CHECK_DB", str(tmp_path / "check.db"))
    audio._emb_cache.clear()
    yield
    audio._emb_cache.clear()


# ---------------------------------------------------------------- tempo

def test_two_agreeing_sources_win():
    assert audio.reconcile_bpm(70.0, 0.9, 140.5, 139.8, 3.0) == (140.2, 0.85, "deezer+essentia")
    bpm, conf, src = audio.reconcile_bpm(120.0, 0.6, 120.4, 119.9, 4.0)
    assert conf == 0.95 and src == "analyzer+deezer+essentia" and abs(bpm - 120.1) < 0.2


def test_octave_disagreement_takes_the_plausible_felt_tempo():
    # analyzer 172 (double time), Essentia 86, no Deezer: 86 lies in the plausible 70-160 band
    assert audio.reconcile_bpm(172.0, 0.8, None, 86.0, 2.0) == (86.0, 0.6, "essentia")


def test_a_weak_measurement_is_only_a_guess():
    bpm, conf, _ = audio.reconcile_bpm(136.4, 0.31, None, 165.0, 0.1)  # Mazzy Star-like ballad
    assert conf < audio.BPM_CONFIDENT
    assert audio.reconcile_bpm(None, None, None, None, None) == (None, 0.0, "")


# ---------------------------------------------------------------- key

def test_key_confidence():
    assert audio.reconcile_key("8A", "8A", 0.9) == ("8A", 0.85, "essentia+analyzer")
    assert audio.reconcile_key("8B", "8A", 0.85) == ("8A", 0.8, "essentia")       # major/minor swap: Essentia
    assert audio.reconcile_key("8B", "3A", 0.5)[1] < audio.KEY_CONFIDENT         # weak and disputed
    key, conf, _ = audio.reconcile_key("6A", None, None)                           # analyzer alone
    assert key == "6A" and conf < audio.KEY_CONFIDENT
    assert not audio.key_sure({"camelot": "6A", "key_conf": conf})


def test_learned_analyzer_key_counts_when_it_is_sure():
    m = audio.ANALYZER_KEY_MODEL
    key, conf, src = audio.reconcile_key("6A", None, None, 0.92, m)
    assert key == "6A" and conf >= audio.KEY_CONFIDENT and src == "analyzer-hpcp"
    assert audio.reconcile_key("6A", None, None, 0.5, m)[1] < audio.KEY_CONFIDENT     # unsure: still a guess
    assert audio.reconcile_key("6A", None, None, 0.95, "krumhansl")[1] == 0.3        # old model: never trusted
    assert audio.reconcile_key("6A", "8A", 0.85, 0.95, m)[0] == "8A"                 # Essentia still leads
    # only an Essentia-measured key goes back to the analyzer as an override, never its own estimate
    assert not audio.reconcile_key("6A", None, None, 0.95, m)[2].startswith("essentia")


def test_unsure_keys_do_not_cost_a_transition():
    a = {"camelot": "1A", "key_conf": 0.3, "bpm": 120, "bpm_conf": 0.9, "energy": 0.5}
    b = {"camelot": "7B", "key_conf": 0.3, "bpm": 120, "bpm_conf": 0.9, "energy": 0.5}
    assert audio.transition_penalty(a, b) == 0.0
    a["key_conf"] = b["key_conf"] = 0.8
    assert audio.transition_penalty(a, b) > 0.0


# ---------------------------------------------------------------- energy

def _emb(v: np.ndarray) -> bytes:
    return struct.pack("<512f", *v.astype(float))


def synthetic(n=1200, seed=0):
    """Tracks whose energy is one direction in the sound vector; two thirds have mood labels."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=n)
    emb, labels, cues, arousal = {}, {}, {}, {}
    for i in range(n):
        v = rng.normal(size=512) * 0.3
        v[0] = truth[i]
        k = str(i)
        emb[k] = _emb(v)
        if i % 3 != 2 and abs(truth[i]) > 0.3:
            labels[k] = int(truth[i] > 0)
        # Essentia cues follow energy too (noisier): danceability, onsets, dynamics, brightness, flux
        cues[k] = (1 + 0.3 * truth[i] + rng.normal() * 0.2, 3 + truth[i] + rng.normal() * 0.5,
                   4 - 0.5 * truth[i] + rng.normal() * 0.5, 1500 * np.exp(0.2 * truth[i]), 0.1 + 0.02 * truth[i])
        arousal[k] = 0.5 + 0.05 * truth[i] + rng.normal() * 0.2
    return truth, emb, labels, cues, arousal


def test_energy_model_learns_and_reports_its_accuracy():
    truth, emb, labels, cues, arousal = synthetic()
    energy, source, q = audio.compute_energy(emb, cues, arousal, labels)
    assert q["cv_auc"] > 0.9 and q["labelled"] == len(labels)
    keys = list(emb)
    corr = np.corrcoef([truth[int(k)] for k in keys], [energy[k] for k in keys])[0, 1]
    assert corr > 0.85
    assert min(energy.values()) == 0.0 and max(energy.values()) == 1.0      # percentiles
    assert set(source.values()) == {"clap"}


def test_tracks_without_a_vector_get_energy_from_essentia_cues():
    truth, emb, labels, cues, arousal = synthetic()
    no_vector = [str(i) for i in range(0, 1200, 4)]
    for k in no_vector:
        emb[k] = None
    energy, source, q = audio.compute_energy(emb, cues, arousal, labels)
    assert all(source[k] == "essentia" for k in no_vector)
    assert q["cue_r2"] > 0.5
    corr = np.corrcoef([truth[int(k)] for k in no_vector], [energy[k] for k in no_vector])[0, 1]
    assert corr > 0.7


def test_loudness_is_not_energy():
    """The old 'energy' was the RMS level. A loud calm track must not come out energetic."""
    truth, emb, labels, cues, arousal = synthetic()
    energy, _, _ = audio.compute_energy(emb, cues, arousal, labels)
    calmest = min(emb, key=lambda k: truth[int(k)])
    assert energy[calmest] < 0.1


# ---------------------------------------------------------------- import with an Essentia check file

def test_import_uses_the_essentia_check_and_covers_tracks_the_analyzer_missed(tmp_path):
    src = sqlite3.connect(tmp_path / "features.db")
    src.execute("""CREATE TABLE features (artist TEXT, title TEXT, album TEXT, duration REAL, bpm REAL, bpm_conf REAL,
        camelot TEXT, energy REAL, valence REAL, dance REAL, acoustic REAL, instrumental REAL, loudness REAL,
        popularity INTEGER, tags TEXT, moods TEXT, embedding BLOB, arousal REAL, rms REAL, deezer_bpm REAL,
        mbid TEXT)""")
    src.execute("INSERT INTO features VALUES ('Air','Remember','Moon',200,172,0.8,'8B',0.6,0.5,0.5,0.2,0.1,-9,10,"
                "NULL,NULL,NULL,0.6,0.2,NULL,'mbid-1')")
    src.commit()
    src.close()
    chk = sqlite3.connect(tmp_path / "check.db")
    chk.execute("""CREATE TABLE checks (rating_key TEXT PRIMARY KEY, path TEXT, bpm REAL, bpm_conf REAL, key TEXT,
        scale TEXT, key_strength REAL, camelot TEXT, dance REAL, onset_rate REAL, dyn_complexity REAL,
        centroid REAL, flux REAL, analysed_at REAL, error TEXT)""")
    chk.executemany("INSERT INTO checks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
        ("1", "/a.flac", 86.0, 3.0, "A", "minor", 0.9, "8A", 1.1, 3.0, 4.0, 1500, 0.1, 0, None),
        ("2", "/b.flac", 124.0, 4.0, "C", "major", 0.88, "8B", 1.3, 4.0, 3.0, 2000, 0.12, 0, None),
        ("3", "/gone.flac", None, None, None, None, None, None, None, None, None, None, None, 0, "No such file"),
    ])
    chk.commit()
    chk.close()
    conn = library_cache.ensure_db_initialized()
    conn.executemany("INSERT INTO tracks (rating_key, title, artist, album, duration_ms) VALUES (?,?,?,?,?)",
                     [("1", "Remember", "Air", "Moon", 200000), ("2", "Not Analysed", "Someone", "X", 180000),
                      ("3", "Gone", "Nobody", "Y", 100000)])
    conn.commit()
    conn.close()
    res = audio.import_features(force=True)
    assert res["success"] and res["matched"] == 2           # track 2 only via Essentia, 3 failed to measure
    f = audio.features_for(["1", "2"])
    assert f["1"]["bpm"] == 86.0 and f["1"]["camelot"] == "8A" and f["1"]["key_conf"] >= audio.KEY_CONFIDENT
    assert f["2"]["bpm"] == 124.0
    st = audio.status()
    assert st["quality"]["essentia_checked"] == 2


def _row(rk, energy=0.5, emb=b"\x00\x01"):
    r = {c: None for c in audio._FEATURE_COLUMNS}
    r.update(rating_key=rk, bpm=120.0, bpm_conf=0.9, key_conf=0.3, energy=energy, embedding=emb)
    return r


def test_import_writes_only_what_changed():
    conn = audio._conn()
    first = audio._write_features(conn, {"1": _row("1"), "2": _row("2"), "3": _row("3")}, [("1", "calm")])
    assert first["inserted"] == 3
    again = audio._write_features(conn, {"1": _row("1"), "2": _row("2"), "3": _row("3")}, [("1", "calm")])
    assert again == {"inserted": 0, "updated": 0, "vectors_rewritten": 0, "removed": 0, "tags_changed": 0,
                     "vectors_changed": 0}
    changed = audio._write_features(conn, {"1": _row("1", energy=0.9), "2": _row("2", emb=b"\x09"), "4": _row("4")},
                                    [("4", "party")])
    assert changed == {"inserted": 1, "updated": 1, "vectors_rewritten": 1, "removed": 1, "tags_changed": 2,
                       "vectors_changed": 3}
    conn.commit()
    got = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT rating_key, energy, embedding FROM audio_features")}
    assert got == {"1": (0.9, b"\x00\x01"), "2": (0.5, b"\x09"), "4": (0.5, b"\x00\x01")}
    assert [tuple(r) for r in conn.execute("SELECT * FROM audio_tags")] == [("4", "party")]
    conn.close()


# ---------------------------------------------------------------- learned mood sound and valence

def _store_vectors(emb):
    conn = audio._conn()
    audio._write_features(conn, {k: _row(k, emb=e) for k, e in emb.items()}, [])
    conn.commit()
    conn.close()
    audio._emb_cache.clear()


def test_mood_model_reaches_tracks_plex_never_tagged():
    truth, emb, _, _, _ = synthetic()
    _store_vectors(emb)
    tagged = {k: ({"Calm", "Soft"} if truth[int(k)] < -0.3 else {"Loud"}) for k in emb if int(k) % 3 != 2}
    bonus, info = audio.mood_model_scores(["Calm", "Soft"], tagged, top=300)
    assert info["mood_model"] == "clap-logistic" and info["mood_model_auc"] > 0.9
    untagged = [k for k in bonus if k not in tagged]
    assert untagged and sum(truth[int(k)] < 0 for k in untagged) / len(untagged) > 0.9
    best = max(bonus, key=bonus.get)
    assert truth[int(best)] < -1


def test_mood_model_steps_aside_without_examples():
    truth, emb, _, _, _ = synthetic()
    _store_vectors(emb)
    bonus, info = audio.mood_model_scores(["Nonexistent"], {k: {"Loud"} for k in emb})
    assert bonus == {} and info["mood_model"] == "too few examples"


def test_valence_model_is_a_percentile_with_its_accuracy():
    truth, emb, labels, _, _ = synthetic()
    valence, q = audio.compute_valence(emb, labels)
    assert q["valence_cv_auc"] > 0.9
    assert min(valence.values()) == 0.0 and max(valence.values()) == 1.0
    keys = list(emb)
    assert np.corrcoef([truth[int(k)] for k in keys], [valence[k] for k in keys])[0, 1] > 0.85


def test_mood_model_is_reused_for_the_same_moods_and_kept_after_an_import_without_new_vectors():
    truth, emb, _, _, _ = synthetic()
    _store_vectors(emb)
    tagged = {k: ({"Calm", "Soft"} if truth[int(k)] < -0.3 else {"Loud"}) for k in emb if int(k) % 3 != 2}
    first = audio.mood_model_scores(["Calm", "Soft"], tagged, top=300)
    assert audio.mood_model_scores(["Soft", "Calm"], tagged, top=300) is first
    conn = audio._conn()
    written = audio._write_features(conn, {k: _row(k, emb=e, energy=0.7) for k, e in emb.items()}, [])
    assert written["vectors_changed"] == 0
    conn.close()


def apply_head(head, emb_bytes):
    """What the analyzer does with the calibration file (RoonSage CalibrationBackfill), in Python."""
    x = np.frombuffer(emb_bytes, dtype="<f4").astype(float)
    x /= np.linalg.norm(x)
    s = float(((x - np.array(head["mean"])) / np.array(head["scale"])) @ np.array(head["weights"]) + head["bias"])
    q = head["quantiles"]
    return float(np.interp(s, q, np.linspace(0, 1, len(q))))


def test_calibration_file_reproduces_mediasage_energy_and_valence(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("ANALYZER_CALIBRATION_PATH", str(tmp_path / "cal.json"))
    truth, emb, labels, cues, arousal = synthetic()
    eh, vh = {}, {}
    energy, _, _ = audio.compute_energy(emb, cues, arousal, labels, head=eh)
    valence, _ = audio.compute_valence(emb, labels, head=vh)
    first = audio.write_calibration(eh, vh, {"mk1": [120.0, 0.9, "8A", 0.8]})
    assert first["changed"] and not audio.write_calibration(eh, vh, {"mk1": [120.0, 0.9, "8A", 0.8]})["changed"]
    cal = json.loads((tmp_path / "cal.json").read_text())
    assert cal["embedding_dim"] == 512 and cal["tracks"] == {"mk1": [120.0, 0.9, "8A", 0.8]}
    for k in list(emb)[:200]:
        assert abs(apply_head(cal["energy"], emb[k]) - energy[k]) < 0.02
        assert abs(apply_head(cal["valence"], emb[k]) - valence[k]) < 0.02


# ---------------------------------------------------------------- which vector a track gets

def _candidate(album, length, vector):
    return (album, length) + (None,) * 12 + (vector,)


def test_vector_comes_from_the_live_copy_when_the_best_match_has_none():
    moved, live, other = _candidate("The Miracle", 300.0, None), _candidate("Greatest Hits", 301.0, b"live"), _candidate("Live", 420.0, b"other")
    best = audio._best([moved, live, other], "The Miracle", 300.0)
    assert best is moved
    assert audio._with_vector(best, [moved, live, other], 300.0) == b"live"
    assert audio._with_vector(best, [moved, other], 300.0) is None       # another recording


def test_title_and_length_match_when_the_artist_is_written_differently():
    a, b = _candidate("Pastoral Impressions", 95.0, b"a"), _candidate("Other", 140.0, b"b")
    long_title = "24preludesop34no15indflatmajor"
    assert audio._by_title([a, b], long_title, "Something else", 96.0) == [a]
    assert audio._by_title([a, b], "warpworm", "Something else", 95.0) == []
    assert audio._by_title([a, b], "warpworm", "Pastoral Impressions", 95.0) == [a]
    assert audio._by_title([a, b], long_title, "Pastoral Impressions", None) == []


def test_a_noted_hash_without_its_vector_is_repaired():
    conn = audio._conn()
    row = {c: None for c in audio._FEATURE_COLUMNS} | {"rating_key": "1", "bpm": 100.0, "embedding": None}
    audio._write_features(conn, {"1": row}, [])
    vector = _emb(np.ones(512))
    conn.execute("UPDATE audio_features SET emb_hash = ?", (audio._emb_hash(vector),))
    audio._write_features(conn, {"1": row | {"embedding": vector}}, [])
    assert conn.execute("SELECT embedding FROM audio_features").fetchone()[0] == vector
    conn.close()
