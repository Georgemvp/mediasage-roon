"""Fork addition: mirroring Plex playlists to Roon as M3U8, and the Mistral provider."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from backend import roon_export
from backend.plex_client import PlexClient


def _item(path, artist="A", title="T", duration=200_000):
    part = SimpleNamespace(file=path)
    return SimpleNamespace(media=[SimpleNamespace(parts=[part])], originalTitle=None,
                           grandparentTitle=artist, title=title, duration=duration)


def test_off_without_env():
    assert not roon_export.is_enabled()
    assert roon_export.export_plex_playlist(MagicMock()) is None
    assert roon_export.status() == {"enabled": False}


def test_relative_paths_and_extinf():
    text, n = roon_export.build_m3u8(
        "Rainy", [{"file": "/Music/Nick Drake/Pink Moon/01.flac", "artist": "Nick Drake", "title": "Pink Moon",
                   "duration_ms": 125_000}, {"file": None}], "/Music/_Playlists")
    assert n == 1
    assert text.splitlines() == ["#EXTM3U", "#PLAYLIST:Rainy", "#EXTINF:125,Nick Drake - Pink Moon",
                                 "../Nick Drake/Pink Moon/01.flac"]


def test_path_mapping(monkeypatch):
    monkeypatch.setenv("ROON_PATH_FROM", "/data/music")
    monkeypatch.setenv("ROON_PATH_TO", "/Volumes/Music")
    text, _ = roon_export.build_m3u8("x", [{"file": "/data/music/A/B/1.flac"}], "/Volumes/Music/_Playlists")
    assert text.splitlines()[-1] == "../A/B/1.flac"


def test_safe_filename():
    assert roon_export.safe_filename('Rain: "cozy" / tea') == "Rain- -cozy- - tea"
    assert roon_export.safe_filename("  ..  ") == "MediaSage playlist"


def test_export_writes_file(tmp_path, monkeypatch):
    folder = tmp_path / "_Playlists"
    monkeypatch.setenv("ROON_PLAYLIST_DIR", str(folder))
    playlist = MagicMock()
    playlist.title = "Saturday rain"
    playlist.items.return_value = [_item(str(tmp_path / "A" / "B" / "01.flac"), "Sade", "By Your Side")]
    result = roon_export.export_plex_playlist(playlist)
    assert result["written"] and result["tracks"] == 1
    text = (folder / "Saturday rain.m3u8").read_text()
    assert "../A/B/01.flac" in text and "Sade - By Your Side" in text
    assert roon_export.status()["playlists"] == 1


def test_export_never_raises(monkeypatch):
    monkeypatch.setenv("ROON_PLAYLIST_DIR", "/nonexistent/readonly")
    playlist = MagicMock()
    playlist.title = "x"
    playlist.items.side_effect = RuntimeError("plex went away")
    assert roon_export.export_plex_playlist(playlist)["written"] is False


def test_plex_client_mirrors_but_not_scratch(tmp_path, monkeypatch):
    monkeypatch.setenv("ROON_PLAYLIST_DIR", str(tmp_path))
    playlist = MagicMock()
    playlist.title = "Mine"
    playlist.items.return_value = [_item(str(tmp_path.parent / "x.flac"))]
    result = {}
    PlexClient._mirror_to_roon(playlist, result)
    assert result["roon"]["written"]
    playlist.reload.assert_called_once()

    scratch = MagicMock()
    scratch.title = PlexClient.SCRATCH_PLAYLIST
    result = {}
    PlexClient._mirror_to_roon(scratch, result)
    assert "roon" not in result


def test_mistral_provider(monkeypatch):
    from backend.llm_client import MISTRAL_BASE_URL, LLMClient
    from backend.models import LLMConfig
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    client = LLMClient(LLMConfig(provider="mistral", api_key="k", model_analysis="mistral-medium-latest",
                                 model_generation="mistral-medium-latest"))
    assert str(client._client.base_url).rstrip("/") == MISTRAL_BASE_URL


def test_mistral_in_catalog():
    from backend.model_catalog import CATALOG_BY_ID
    assert CATALOG_BY_ID["mistral-medium-latest"].provider == "mistral"


def test_prompt_analysis_offers_most_used_genres(monkeypatch):
    """Without genre groups the AI sees 30 genres: the most used ones, not the first 30 by name."""
    from unittest.mock import patch
    from backend import analyzer
    genres = [{"name": f"A{i:03d}", "count": 1} for i in range(40)] + [{"name": "Zydeco Jazz", "count": 500}]
    llm = MagicMock()
    llm.analyze.return_value = MagicMock(input_tokens=1, output_tokens=1, estimated_cost=lambda: 0.0)
    llm.parse_json_response.return_value = {"genres": ["Zydeco Jazz"], "decades": []}
    with patch.object(analyzer, "get_llm_client", return_value=llm), \
         patch.object(analyzer, "get_current_media_client", return_value=MagicMock()), \
         patch.object(analyzer.library_cache, "has_cached_tracks", return_value=True), \
         patch.object(analyzer.library_cache, "get_cached_genre_decade_stats", return_value={"genres": genres, "decades": []}), \
         patch.object(analyzer.genre_groups, "is_active", return_value=False):
        try:
            analyzer.analyze_prompt("jazz")
        except Exception:
            pass
    sent = llm.analyze.call_args[0][0]
    assert "Zydeco Jazz" in sent


def test_spread_artists():
    from backend.generator import spread_artists
    from backend.models import Track

    def t(k, a):
        return Track(rating_key=k, title=k, artist=a, album="x", duration_ms=1, year=2000, genres=[], art_url="")
    out = spread_artists([t("1", "Einaudi"), t("2", "Einaudi"), t("3", "Einaudi"), t("4", "Sade"), t("5", "Cohen")])
    artists = [x.artist for x in out]
    assert sorted(x.rating_key for x in out) == ["1", "2", "3", "4", "5"]
    assert all(a != b for a, b in zip(artists, artists[1:-1]))  # only the forced tail may repeat
    assert out[0].rating_key == "1"


def test_mistral5_reasoning_parts_and_effort():
    from unittest.mock import MagicMock

    from backend.llm_client import LLMClient, _text_content

    assert _text_content([{"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
                          {"type": "text", "text": "[1]"}]) == "[1]"
    assert _text_content("plain") == "plain" and _text_content(None) == ""

    client = LLMClient.__new__(LLMClient)
    client.provider = "mistral"
    client._client = MagicMock()
    msg = MagicMock(content=[{"type": "thinking"}, {"type": "text", "text": '["Warm"]'}])
    client._client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=msg)], usage=MagicMock(prompt_tokens=10, completion_tokens=5))
    out = client._complete_openai("p", "s", "mistral-5-flash")
    assert out.content == '["Warm"]'
    assert client._client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "low"
    client._complete_openai("p", "s", "mistral-medium-latest")
    assert "reasoning_effort" not in client._client.chat.completions.create.call_args.kwargs
