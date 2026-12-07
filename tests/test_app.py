"""The web app and API run the final v2.3 system end to end."""
import pytest
from fastapi.testclient import TestClient

from pramana import config as C

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "pramana_v23.joblib").exists(), reason="models/pramana_v23.joblib missing")


@pytest.fixture(scope="module")
def client():
    from pramana.api.app import app
    return TestClient(app)


def test_pages_and_metadata(client):
    for path in ("/", "/api/meta", "/api/provenance", "/api/presets", "/api/results"):
        assert client.get(path).status_code == 200, path
    assert client.get("/api/provenance").json()["model_version"] == "2.3"


def test_every_preset_returns_a_decision(client):
    for p in client.get("/api/presets").json():
        r = client.post("/api/verify", json={**p["request"], "save": False})
        assert r.status_code == 200, p["id"]
        assert r.json()["decision"] in {"ACCEPT", "REVIEW", "FLAG"}, p["id"]


def test_unit_error_is_flagged(client):
    p = next(p for p in client.get("/api/presets").json() if p["id"] == "unit_error")
    assert client.post("/api/verify", json={**p["request"], "save": False}).json()["decision"] == "FLAG"


def test_unknown_crop_is_rejected(client):
    r = client.post("/api/verify", json={"crop": "Banana", "state": "Punjab", "season": "Kharif", "year": 2012})
    assert r.status_code == 422
