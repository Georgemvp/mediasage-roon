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


def test_titles_slots_and_target_day():
    assert dayparts.title(4, "avond") == "Vrijdagavond (dagdeel)"
    assert dayparts.run_slot(4, "avond") == (4, 17)
    assert dayparts.run_slot(5, "ochtend") == (5, 5)
    assert dayparts.run_slot(4, "nacht") == (4, 23)
    sat = date(2026, 12, 19)
    assert dayparts.target_day(sat, 4) == date(2026, 12, 25)
    assert dayparts.target_day(sat, 5) == sat and dayparts.target_day(sat, None) == sat
    assert dayparts.prompt_for(6, "middag", " veel jazz ") == "Muziek voor zondagmiddag. veel jazz"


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


def test_setup_creates_missing_only(db, monkeypatch):
    from backend import config

    media = MagicMock()
    media.is_connected.return_value = True
    media.get_machine_identifier.return_value = "srv"
    media.create_playlist.side_effect = lambda name, keys, desc: {"success": True, "playlist_id": name}
    monkeypatch.setattr(config, "get_current_media_client", lambda: media)
    seen = []
    monkeypatch.setattr(dayparts, "_generate", lambda req: seen.append(req) or (["1", "2"], "n", 0.01))

    scheduler.create_schedule(playlist_id="x", playlist_title="Vrijdagavond (dagdeel)", server_id="srv",
                              request={"prompt": "p", "genres": [], "decades": [], "moment_weekday": 4,
                                       "moment_daypart": "avond"},
                              frequency="weekly", hour=17, weekday=4, tz_name="Europe/Amsterdam")
    assert dayparts.setup([4, 5], ["avond"], {"taste": "soul", "seasonal": "strong"})
    for _ in range(100):
        if not dayparts.state()["running"]:
            break
        time.sleep(0.02)
    st = dayparts.state()
    assert st["created"] == ["zaterdagavond"] and st["skipped"] == ["vrijdagavond"] and not st["errors"]
    assert seen[0]["moment_weekday"] == 5 and seen[0]["seasonal"] == "strong"
    assert seen[0]["prompt"] == "Muziek voor zaterdagavond. soul"
    made = [s for s in scheduler.list_schedules() if s["playlist_title"] == "Zaterdagavond (dagdeel)"][0]
    assert (made["frequency"], made["weekday"], made["hour"]) == ("weekly", 5, 17)
    with pytest.raises(ValueError):
        dayparts.setup([], ["avond"], {})
