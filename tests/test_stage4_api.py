"""Tests for Stage 4 backend routers, new Roon endpoints, presets CRUD, SSRF check & optional auth."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import library_cache, roon_control
from backend import main as main_mod


def _client():
    return TestClient(main_mod.app)


def test_presets_crud(tmp_path, monkeypatch):
    monkeypatch.setattr(library_cache, "DB_PATH", tmp_path / "p.db")
    monkeypatch.setattr(library_cache, "_schema_initialized", False)
    client = _client()
    assert client.get("/api/presets").json() == {"presets": []}

    created = client.post(
        "/api/presets",
        json={"name": "Rainy Jazz", "prompt": "quiet jazz for rain", "filters": {"energy_arc": "wind_down"}},
    )
    assert created.status_code == 201
    pid = created.json()["id"]

    listed = client.get("/api/presets").json()["presets"]
    assert len(listed) == 1 and listed[0]["name"] == "Rainy Jazz"

    assert client.delete(f"/api/presets/{pid}").status_code == 204
    assert client.delete(f"/api/presets/{pid}").status_code == 404


def test_roon_control_volume_play_album_routes():
    client = _client()
    with patch.object(roon_control, "transport") as m_tr:
        res = client.post("/api/roon/control", json={"zone_id": "z1", "action": "playpause"})
        assert res.status_code == 200 and res.json()["ok"] is True
        m_tr.assert_called_once_with("z1", "playpause")

    with patch.object(roon_control, "volume") as m_vol:
        res = client.post("/api/roon/volume", json={"zone_id": "z1", "how": "mute"})
        assert res.status_code == 200
        m_vol.assert_called_once_with("z1", "mute", 0.0)

    with patch.object(roon_control, "play_album") as m_alb:
        res = client.post("/api/roon/play-album", json={"zone_id": "z1", "artist": "Air", "album": "Moon Safari"})
        assert res.status_code == 200
        m_alb.assert_called_once_with("z1", "Air", "Moon Safari")


def test_ssrf_validation_on_ollama_routes():
    client = _client()
    assert client.get("/api/ollama/status?url=http://169.254.169.254/latest/meta-data").status_code == 400
    assert client.get("/api/ollama/status?url=file:///etc/passwd").status_code == 400
    with patch.object(main_mod, "get_ollama_status", return_value={"connected": False, "url": "http://localhost:11434"}):
        assert client.get("/api/ollama/status?url=http://localhost:11434").status_code == 200


def test_optional_api_token_middleware(monkeypatch):
    client = _client()
    monkeypatch.setenv("MEDIASAGE_API_TOKEN", "secret-123")
    assert client.get("/api/livez").status_code == 200
    assert client.get("/api/presets").status_code == 401
    assert client.get("/api/presets", headers={"X-API-Token": "wrong"}).status_code == 401
    assert client.get("/api/presets", headers={"X-API-Token": "secret-123"}).status_code == 200
    assert client.get("/api/presets", headers={"Authorization": "Bearer secret-123"}).status_code == 200
