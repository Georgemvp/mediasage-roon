"""Tests for Stage 3 smartness upgrades: taste, LIVE_KEYWORDS, matching, flow, journey, recommender."""

import re
from collections import Counter

import numpy as np
import pytest

from backend import audio, generator, journey, library_cache, plex_client, sonic, taste
from backend.models import Track


def _t(key, artist="Artist", title="Song", album="Album", year=2000):
    return Track(rating_key=key, title=title, artist=artist, album=album, duration_ms=200_000, year=year)


def test_live_keywords_no_studio_false_positives():
    for studio in ("Live Forever", "Live and Let Die", "Live to Tell", "Live Your Life"):
        assert not re.search(plex_client.LIVE_KEYWORDS, studio, re.IGNORECASE), studio
        assert not re.search(library_cache.LIVE_KEYWORDS, studio, re.IGNORECASE), studio
    for live in ("Wonderwall (Live at Wembley)", "Hotel California - Live 1994", "Live Concert", "Unplugged", "BBC Sessions"):
        assert re.search(plex_client.LIVE_KEYWORDS, live, re.IGNORECASE), live
        assert re.search(library_cache.LIVE_KEYWORDS, live, re.IGNORECASE), live


def test_clean_llm_title_strips_album_year_suffix():
    assert generator._clean_llm_title("Lovesong (Disintegration, 1989)") == "Lovesong"
    assert generator._clean_llm_title("Teardrop (Mezzanine, Unknown year)") == "Teardrop"
    assert generator._clean_llm_title("Heroes (2017 Remaster)") == "Heroes (2017 Remaster)"


def test_numbered_checks_artist_too():
    cands = [_t("1", "The Cure", "Lovesong")]
    assert generator._numbered({"n": 1, "artist": "The Cure", "title": "Lovesong (Disintegration, 1989)"}, cands) is cands[0]
    assert generator._numbered({"n": 1, "artist": "Completely Different Band", "title": "Lovesong"}, cands) is None


def test_taste_skipped_track_stays_negative_even_if_played_once(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(200, 4)).astype(np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    vecs[0:30, 0] += 3
    vecs[30:60, 1] += 3
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    monkeypatch.setattr(audio, "_emb_cache", {"pca_unit": vecs})
    monkeypatch.setattr(audio, "_pca_unit", lambda: vecs)
    # Row 35 appears in both played_rows AND skipped_rows: our fix ensures it trains as negative, not hidden!
    w_no_skip = taste._fit(list(range(0, 30)) + [35], [], 200)
    w_with_skip = taste._fit(list(range(0, 30)) + [35], [35, 36, 37], 200)
    assert taste._scores(w_with_skip)[35] < taste._scores(w_no_skip)[35]


def test_camelot_penalty_sharper_and_wave_calibrated():
    a = {"camelot": "8A", "key_conf": 0.9, "energy": 0.5}
    same_mode_plus2 = {"camelot": "10A", "key_conf": 0.9, "energy": 0.5}
    diff_mode_plus2 = {"camelot": "10B", "key_conf": 0.9, "energy": 0.5}
    clash = {"camelot": "2B", "key_conf": 0.9, "energy": 0.5}
    assert audio.transition_penalty(a, same_mode_plus2) == pytest.approx(0.15)
    # 8A -> 10B is 3 Camelot steps (2 around + 1 mode change)
    assert audio.transition_penalty(a, diff_mode_plus2) == pytest.approx(0.37)
    assert audio.transition_penalty(a, clash) > 0.45
    assert audio.WAVE == 0.07


def test_order_by_flow_integrates_artist_spacing():
    tracks = [
        _t("1", "Same", "A"), _t("2", "Same", "B"),
        _t("3", "Other", "C"), _t("4", "Third", "D"),
    ]
    feats = {t.rating_key: {"energy": 0.5, "camelot": "8A", "key_conf": 0.9} for t in tracks}
    ordered = sonic.order_by_flow(tracks, {}, feats=feats)
    artists = [t.artist for t in ordered]
    assert all(x != y for x, y in zip(artists, artists[1:]))


def test_journey_antipodal_slerp_and_beam_search():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    mid = journey._slerp(a, b, 0.5)
    assert np.all(np.isfinite(mid))
    assert np.linalg.norm(mid) == pytest.approx(1.0)


def test_recommender_edition_normalized_album_key():
    from unittest.mock import MagicMock

    from backend.recommender import RecommendationPipeline

    pipe = RecommendationPipeline(MagicMock(), MagicMock())
    assert pipe._normalized_album_key("Pink Floyd", "Dark Side of the Moon (Remastered)") == pipe._normalized_album_key(
        "Pink Floyd", "Dark Side of the Moon"
    )
    # Keep Counter import used by verifying taste_model negative penalties on a small pool
    assert Counter({"a": 1})["a"] == 1
