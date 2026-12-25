"""Tests for Stage 1 stability & reliability fixes."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from backend import library_cache, roon_export, roon_plays, runlog, scheduler
from backend.llm_client import LLMClient, LLMResponse
from backend.models import LLMConfig


def _mock_llm_client() -> LLMClient:
    cfg = LLMConfig(provider="openai", api_key="k", model_analysis="gpt-4.1", model_generation="gpt-4.1-mini")
    with patch("backend.llm_client.openai"):
        return LLMClient(cfg)


def test_parse_json_smart_quotes_and_bracketed_prose():
    client = _mock_llm_client()
    # Curly quotes and prose containing [25] before the real JSON array
    content = 'Here are [25] tracks:\n[{"artist": \u201cRadiohead\u201d, "title": \u201cCreep\u201d}]'
    res = LLMResponse(content=content, input_tokens=1, output_tokens=1, model="test")
    parsed = client.parse_json_response(res)
    assert parsed == [{"artist": "Radiohead", "title": "Creep"}]


def test_extract_json_bounds_skips_numeric_brackets():
    client = _mock_llm_client()
    text = 'Selecting [3] great songs: [{"n": 1, "artist": "A", "title": "B"}] Enjoy!'
    assert client._extract_json_bounds(text) == '[{"n": 1, "artist": "A", "title": "B"}]'


def test_parse_json_repair_rejects_plain_string():
    client = _mock_llm_client()
    res = LLMResponse(content="I cannot comply with that request.", input_tokens=1, output_tokens=1, model="test")
    with pytest.raises(ValueError):
        client.parse_json_response(res)


def test_openai_truncation_raises():
    client = _mock_llm_client()
    client.provider = "mistral"
    client._client = MagicMock()
    choice = MagicMock(finish_reason="length", message=MagicMock(content='[{"n": 1'))
    client._client.chat.completions.create.return_value = MagicMock(choices=[choice], usage=None)
    with pytest.raises(RuntimeError, match="truncated"):
        client._complete_openai("p", "s", "mistral-5-flash")


def _chat_response(finish_reason, content, output_tokens):
    choice = MagicMock(finish_reason=finish_reason, message=MagicMock(content=content))
    return MagicMock(choices=[choice], usage=MagicMock(prompt_tokens=100, completion_tokens=output_tokens))


def _mistral_client(*responses):
    client = _mock_llm_client()
    client.provider = "mistral"
    client._client = MagicMock()
    client._client.chat.completions.create.side_effect = list(responses)
    return client


def test_truncated_reasoning_answer_is_tried_once_more():
    """A reasoning model sometimes keeps thinking up to the limit; the same prompt then works the next time."""
    client = _mistral_client(_chat_response("length", "", 32000), _chat_response("stop", "[1, 2]", 9000))
    response = client._complete("p", "s", "mistral-5-flash")
    assert response.content == "[1, 2]"
    # The cut-off answer is billed too
    assert (response.input_tokens, response.output_tokens) == (200, 41000)


def test_truncated_twice_gives_up():
    client = _mistral_client(*[_chat_response("length", "", 32000) for _ in range(3)])
    with pytest.raises(RuntimeError, match="truncated"):
        client._complete("p", "s", "mistral-5-flash")
    assert client._client.chat.completions.create.call_count == 2


def test_truncated_answer_without_reasoning_is_not_retried():
    """Without thinking the answer itself is too long, so a second try would only cost money."""
    client = _mistral_client(*[_chat_response("length", "[1", 8192) for _ in range(2)])
    with pytest.raises(RuntimeError, match="truncated"):
        client._complete("p", "s", "some-model-without-effort")
    assert client._client.chat.completions.create.call_count == 1


def test_roon_export_nfc_and_multipart():
    import unicodedata

    nfd_path = unicodedata.normalize("NFD", "/Music/Björk/Café/01.flac")
    text, n = roon_export.build_m3u8("Test", [{"file": nfd_path, "artist": "Björk", "title": "Café"}], "/Music/_Playlists")
    assert n == 1
    rel = text.splitlines()[-1]
    assert rel == unicodedata.normalize("NFC", rel)

    item = SimpleNamespace(
        media=[
            SimpleNamespace(parts=[SimpleNamespace(file=None)]),
            SimpleNamespace(parts=[SimpleNamespace(file="/Music/ok.flac")]),
        ],
        originalTitle=None,
        grandparentTitle="Artist",
        title="Title",
        duration=180000,
    )
    pl = SimpleNamespace(items=lambda: [item])
    tracks = roon_export.tracks_from_plex_playlist(pl)
    assert tracks[0]["file"] == "/Music/ok.flac"


def test_roon_plays_scrub_not_completed_and_flush(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "rp.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    roon_plays._ensured_dbs.clear()
    roon_plays._zones.clear()
    conn = library_cache.ensure_db_initialized()
    conn.execute("INSERT INTO tracks (rating_key, title, artist, album) VALUES ('1', 'Teardrop', 'Massive Attack', 'Mezzanine')")
    conn.commit()
    conn.close()

    def zone(seek, state="playing", length=300):
        return {
            "display_name": "Desk",
            "state": state,
            "seek_position": seek,
            "now_playing": {
                "seek_position": seek,
                "length": length,
                "three_line": {"line1": "Teardrop", "line2": "Massive Attack", "line3": "Mezzanine"},
            },
        }

    # Start playing, scrub ahead to 290s after only 3s elapsed -> must be skipped, NOT completed
    roon_plays.observe("z", zone(0), 1000.0)
    roon_plays.observe("z", zone(290), 1003.0)
    assert roon_plays.flush(now=1004.0) == 1
    rows = roon_plays.plays(0)
    assert len(rows) == 1
    assert rows[0][2] == "skipped"


def test_roon_plays_rematch(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "rp2.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    roon_plays._ensured_dbs.clear()
    conn = library_cache.ensure_db_initialized()
    roon_plays._ensure(conn)
    conn.execute("INSERT INTO roon_plays VALUES (1000, 'Desk', 'Massive Attack', 'Teardrop', 'Mezzanine', 300, 290, 'completed', NULL)")
    conn.execute("INSERT INTO tracks (rating_key, title, artist, album) VALUES ('42', 'Teardrop', 'Massive Attack', 'Mezzanine')")
    conn.commit()
    conn.close()
    assert roon_plays.rematch() == 1
    assert roon_plays.plays(0)[0][1] == "42"


def test_runlog_reads_across_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(runlog, "MAX_BYTES", 400)
    for i in range(15):
        runlog.write("runs", {"run_id": f"r{i}", "outcome": "ok", "pad": "a" * 80})
    recs = runlog.read("runs", limit=10)
    assert len(recs) == 10
    assert recs[0]["run_id"] == "r14"
    assert recs[9]["run_id"] == "r5"


def test_scheduler_clear_stale_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "sched.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    s = scheduler.create_schedule(
        playlist_id="1", playlist_title="Mix", server_id="srv",
        request={"prompt": "x", "track_count": 10}, frequency="daily", hour=6, weekday=0, tz_name="UTC",
    )
    scheduler._write(s["id"], {"running_since": datetime.now(timezone.utc).isoformat()})
    assert scheduler.get_schedule(s["id"])["is_running"] is True
    assert scheduler.clear_stale_runs() == 1
    assert scheduler.get_schedule(s["id"])["is_running"] is False
