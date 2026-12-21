"""Fork addition: daypart playlists (backend/dayparts.py) and weather context (backend/weather.py)."""

import time
from datetime import date, datetime
from unittest.mock import MagicMock

import pytest

from backend import dayparts, library_cache, scheduler, weather


def test_vibes_differ_per_moment():
    fri_eve = dayparts.context(4, "avond")
    assert "Friday evening (18:00-24:00)" in fri_eve and "weekend starts" in fri_eve
    assert "Saturday morning" in dayparts.context(5, "ochtend") and "lazy" in dayparts.context(5, "ochtend")
    assert "Sunday afternoon" in dayparts.context(6, "middag")
    assert "weekday evening" in dayparts.context(2, "avond")   # Wednesday falls back to weekday
    assert dayparts.context(None, "avond") == "" and dayparts.context(3, "ontbijt") == ""


def test_moment_at_and_coming():
    assert dayparts.at(datetime(2026, 12, 25, 19)) == (4, "avond")          # Friday evening
    assert dayparts.at(datetime(2026, 12, 26, 2)) == (4, "nacht")           # Saturday 02:00 = Friday night
    assert dayparts.coming(datetime(2026, 12, 25, 17)) == (4, "avond")      # 17:00 run fills Friday evening
    assert dayparts.coming(datetime(2026, 12, 25, 23)) == (4, "nacht")
    assert dayparts.coming(datetime(2026, 12, 26, 5)) == (5, "ochtend")
    assert dayparts.coming(datetime(2026, 12, 26, 9)) == (5, "ochtend")     # made mid-morning: this morning
    sat = date(2026, 12, 19)
    assert dayparts.target_day(sat, 4) == date(2026, 12, 25)
    assert dayparts.target_day(sat, 5) == sat and dayparts.target_day(sat, None) == sat
    assert dayparts.prompt_for(" veel jazz ").endswith("weer. veel jazz")


def test_dayparts_schedule_slots():
    from datetime import timezone
    from zoneinfo import ZoneInfo

    ams = ZoneInfo("Europe/Amsterdam")
    nxt = scheduler.next_run_at("dayparts", 0, 0, "Europe/Amsterdam", after=datetime(2026, 12, 25, 12, 30, tzinfo=ams))
    assert nxt.astimezone(ams).hour == 17
    nxt = scheduler.next_run_at("dayparts", 0, 0, "Europe/Amsterdam", after=datetime(2026, 12, 25, 23, 0, tzinfo=ams))
    assert nxt.astimezone(ams) == datetime(2026, 12, 26, 5, 0, tzinfo=ams)
    assert nxt.tzinfo == timezone.utc
    assert scheduler.RUNS_PER_MONTH["dayparts"] > 120


HOURLY = {
    "time": [f"2026-12-25T{h:02d}:00" for h in range(24)],
    "temperature_2m": [3] * 18 + [6, 6, 5, 5, 4, 4],
    "precipitation": [0] * 18 + [1.0, 2.0, 0.5, 0, 0, 0],
    "weather_code": [3] * 18 + [61, 63, 61, 3, 3, 3],
    "wind_speed_10m": [10] * 18 + [35] * 6,
    "cloud_cover": [100] * 24,
}


def test_weather_summary_and_text(monkeypatch):
    monkeypatch.setenv("WEATHER", "on")
    w = weather.summarize(HOURLY, date(2026, 12, 25), 18, 24)
    assert (w["en"], w["temp"], w["rain_mm"], w["wind_kmh"]) == ("rain", 5, 3.5, 35)
    # Mostly dry with one shower is not a rainy period
    assert weather.summarize(HOURLY, date(2026, 12, 25), 6, 19)["en"] == "overcast"
    assert weather.summarize(HOURLY, date(2026, 12, 26), 6, 12) is None
    monkeypatch.setattr(weather, "_cache", {"t": time.time(), "data": HOURLY})
    text, _ = weather.for_moment(date(2026, 12, 25), 18, 24, "Friday evening")
    assert text.startswith("Weather forecast for Friday evening: rain, 5°C, 3.5 mm rain, windy")
    monkeypatch.setenv("WEATHER", "off")
    assert weather.for_moment(date(2026, 12, 25), 18, 24, "x") == ("", None)


def test_weather_failure_is_silent(monkeypatch):
    monkeypatch.setenv("WEATHER", "on")
    monkeypatch.setattr(weather, "_cache", {"t": 0.0, "data": None})
    monkeypatch.setattr(weather.urllib.request, "urlopen", MagicMock(side_effect=OSError("offline")))
    assert weather.for_now(datetime(2026, 12, 25, 18)) == ("", None)


def test_generator_gets_moment_and_weather(monkeypatch):
    from backend import generator
    from backend.models import Track

    monkeypatch.setenv("WEATHER", "on")
    monkeypatch.setattr(weather, "_cache", {"t": time.time(), "data": HOURLY})
    monkeypatch.setattr(library_cache, "has_cached_tracks", lambda: False)
    media = MagicMock()
    media.get_random_tracks.return_value = [Track(rating_key="1", title="T1", artist="A1", album="X", duration_ms=1)]
    monkeypatch.setattr(generator, "get_current_media_client", lambda: media)
    monkeypatch.setattr(library_cache, "save_result", lambda **kw: "r1")
    llm = MagicMock()
    llm.generate.return_value = MagicMock(input_tokens=1, output_tokens=1, total_tokens=2, estimated_cost=lambda: 0)
    llm.parse_json_response.return_value = [{"artist": "A1", "title": "T1"}]
    monkeypatch.setattr(generator, "get_llm_client", lambda: llm)
    monkeypatch.setattr(generator, "generate_narrative", lambda *a: ("T", "n"))
    list(generator.generate_playlist_stream(prompt="x", genres=[], decades=[], today=date(2026, 12, 19),
                                            moment_weekday=4, moment_daypart="avond"))
    prompt = llm.generate.call_args[0][0]
    assert "Moment: This playlist is for Friday evening" in prompt
    assert "Weather forecast for Friday evening: rain" in prompt
    assert "Date: Friday 25 December 2026" in prompt and "Christmas (today)" in prompt


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "cache.db")
    monkeypatch.setattr(library_cache, "DATA_DIR", tmp_path)
    monkeypatch.setattr(library_cache, "_schema_initialized", False)


def test_create_rolling_playlist(db, monkeypatch):
    from backend import config

    media = MagicMock()
    media.is_connected.return_value = True
    media.get_machine_identifier.return_value = "srv"
    media.create_playlist.return_value = {"success": True, "playlist_id": "99"}
    monkeypatch.setattr(config, "get_current_media_client", lambda: media)
    seen = []
    monkeypatch.setattr(dayparts, "_generate", lambda req: seen.append(req) or (["1", "2"], "Vrijdagavond · n", 0.02, "Vrijdagavond"))
    assert dayparts.create_rolling({"taste": "soul", "seasonal": "strong"})
    for _ in range(100):
        if not dayparts.state()["running"]:
            break
        time.sleep(0.02)
    assert dayparts.state()["error"] is None
    assert seen[0]["moment_auto"] is True and seen[0]["seasonal"] == "strong" and seen[0]["prompt"].endswith("soul")
    media.create_playlist.assert_called_once_with("Dagdeelmix · Vrijdagavond", ["1", "2"], "Vrijdagavond · n")
    [s] = dayparts.rolling_schedules()
    assert s["frequency"] == "dayparts" and s["playlist_title"] == "Dagdeelmix · Vrijdagavond"
    assert s["cost_per_month"] == pytest.approx(0.02 * 4 * 365 / 12)


def test_scheduled_run_labels_the_moment(monkeypatch):
    from backend.models import GenerateRequest

    def stream(**kwargs):
        assert kwargs["moment_auto"] is True
        yield 'event: tracks\ndata: {"batch": [{"rating_key": "9"}], "index": 0}\n\n'
        yield 'event: complete\ndata: {"estimated_cost": 0.01, "narrative": "n", "moment_label": "Zondagmiddag"}\n\n'

    monkeypatch.setattr(scheduler, "generate_playlist_stream", stream)
    _, narrative, _, label = scheduler._generate(GenerateRequest(prompt="x", genres=[], decades=[], moment_auto=True))
    assert narrative == "Zondagmiddag · n" and label == "Zondagmiddag"


def test_moment_title():
    assert scheduler.moment_title("Dagdeelmix", "Zaterdagavond") == "Dagdeelmix · Zaterdagavond"
    assert scheduler.moment_title("Dagdeelmix · Zaterdagavond", "Zaterdagnacht") == "Dagdeelmix · Zaterdagnacht"
    assert scheduler.moment_title("Mix · Thuis", "Maandagochtend") == "Mix · Thuis · Maandagochtend"


def test_refresh_renames_rolling_playlist(db, monkeypatch):
    s = scheduler.create_schedule(playlist_id="99", playlist_title="Dagdeelmix · Zaterdagavond", server_id="srv",
                                  request={"prompt": "p", "genres": [], "decades": [], "moment_auto": True},
                                  frequency="dayparts", hour=0, tz_name="Europe/Amsterdam")
    media = MagicMock()
    media.is_connected.return_value = True
    media.get_machine_identifier.return_value = "srv"
    media.get_playlists.return_value = [MagicMock(rating_key="99")]
    media.get_playlist_track_keys.return_value = []
    media.update_playlist.return_value = {"success": True, "tracks_added": 1}
    monkeypatch.setattr(scheduler, "get_current_media_client", lambda: media)
    monkeypatch.setattr(scheduler, "get_llm_client", lambda: object())
    monkeypatch.setattr(scheduler, "_generate", lambda req, prev, reasons=None, **_: (["1"], "Zaterdagnacht · n", 0.01, "Zaterdagnacht"))
    scheduler._refresh(scheduler.get_schedule(s["id"]))
    media.rename_playlist.assert_called_once_with("99", "Dagdeelmix · Zaterdagnacht")
    assert scheduler.get_schedule(s["id"])["playlist_title"] == "Dagdeelmix · Zaterdagnacht"
    # Switched off: the name stays
    scheduler.update_request(s["id"], {"moment_title": False})
    media.rename_playlist.reset_mock()
    scheduler._refresh(scheduler.get_schedule(s["id"]))
    media.rename_playlist.assert_not_called()
