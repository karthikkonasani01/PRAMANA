"""The FastAPI service behind the dashboard."""
import pytest
from fastapi.testclient import TestClient

from pramana import config as C


@pytest.fixture(scope="module")
def client(pr):            # `pr` skips the module when the model has not been trained yet
    from pramana.api.app import app
    return TestClient(app)


# "normal" is ACCEPT with the pinned versions (requirements-lock.txt) and may be REVIEW with others
# Documented decisions of the deployed engine (v2.1 and v2.2). Contradictions that are Part A vetoes must be FLAG;
# contradictions that are only warnings (season mismatch, bumper claim in a drought) must never be ACCEPTed.
EXPECTED = {"normal": {"ACCEPT", "REVIEW"}, "drought_ok": {"ACCEPT", "REVIEW"}, "unit_error": {"FLAG"},
            "season": {"REVIEW", "FLAG"}, "drought": {"REVIEW", "FLAG"}, "soil": {"FLAG"}, "audit": {"FLAG"},
            "district": {"ACCEPT", "REVIEW", "FLAG"}}


def test_dashboard_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "प्रमाण" in r.text


def test_meta(client):
    m = client.get("/api/meta").json()
    assert len(m["crops"]) == 8
    assert m["accept_threshold"] >= m["flag_threshold"]     # equal = no REVIEW band was needed on 2010-11
    assert abs(sum(m["weights"].values()) - 1) < 1e-9


def test_case_inputs(client):
    r = client.get("/api/case", params={"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2012}).json()
    assert r["record_exists"]
    assert r["inputs"]["rain_season_mm"] is not None          # IMD rainfall: verified source, always used
    if client.get("/api/provenance").json()["model_version"] in ("2.2", "2.3"):
        # v2.2 primary configuration: NASA POWER and SoilGrids are excluded (provenance unverified)
        assert r["inputs"]["t2m"] is None and r["inputs"]["soil_ph"] is None
    else:
        assert r["split"] == "test" and r["inputs"]["t2m"] is not None and r["inputs"]["soil_ph"] is not None


@pytest.mark.parametrize("preset_id", list(EXPECTED))
def test_presets_give_the_documented_decisions(client, preset_id):
    preset = next(p for p in client.get("/api/presets").json() if p["id"] == preset_id)
    r = client.post("/api/verify", json=preset["request"])
    assert r.status_code == 200
    out = r.json()
    assert out["decision"] in EXPECTED[preset_id]
    assert 0 <= out["agronomic_consistency_score"] <= 1
    assert set(out["agents"]) == {"historical", "crop_requirement", "weather", "soil", "yield_prediction"}
    assert out["model_version"].startswith("2") and 0 <= out["v2"]["risk_of_large_error"] <= 1
    assert out["v1"]["decision"] in {"ACCEPT", "REVIEW", "FLAG"} and "units" in out


def test_verify_returns_the_full_evidence_trail_and_accepts_overrides(client):
    req = {"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2012, "candidate_yield": 4.0,
           "srad": 19.5, "soil_cec": 12.0, "soil_n_g_kg": 1.1, "rain_normal_mm": 480.0, "soil_source": "field_test"}
    out = client.post("/api/verify", json=req).json()
    for k in ["decision", "agronomic_consistency_score", "penalty_parts", "agents", "actual_yield_t_ha",
              "crop_ceiling_t_ha", "district_record", "thresholds", "explanation", "reasons"]:
        assert k in out, k
    assert set(out["penalty_parts"]) == {"model_uncertainty", "unusual_inputs", "missing_evidence"}
    assert out["candidate_yield_t_ha"] == 4.0 and out["candidate_source"] == "user supplied"
    assert out["case"]["srad"] == 19.5 and out["case"]["soil_cec"] == 12.0 and out["case"]["rain_normal_mm"] == 480.0
    assert out["agents"]["soil"]["extras"]["soil_source"] == "field test"
    assert out["crop_ceiling_t_ha"] == 6.5 and out["district_record"]["n_districts"] >= 10


def test_unknown_crop_is_rejected(client):
    r = client.post("/api/verify", json={"crop": "Banana", "state": "Punjab", "season": "Kharif", "year": 2012})
    assert r.status_code == 422


def test_figures_cannot_escape_the_figure_folder(client):
    assert client.get("/figures/does_not_exist.png").status_code == 404
    assert client.get("/figures/..%2F..%2Fpramana%2Fconfig.py").status_code == 404


def test_results_endpoint(client):
    if not (C.TABLES / "stage6_pramana_by_scenario.csv").exists():
        pytest.skip("run scripts/04_evaluate.py first")
    r = client.get("/api/results").json()
    assert {"by_scenario", "fair", "prediction"} <= set(r)


def test_web_app_and_classic_dashboard_are_served(client):
    assert "PRAMANA" in client.get("/").text
    assert client.get("/app/app.js").status_code == 200
    assert client.get("/app/img/earth.jpg").status_code == 200
    assert "प्रमाण" in client.get("/classic").text


def test_checks_are_saved_listed_and_reloaded(client):
    q = {"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2012}
    out = client.post("/api/verify", json=q).json()
    rid = out["run_id"]
    listed = client.get("/api/runs", params={"crop": "Rice"}).json()
    assert any(r["run_id"] == rid for r in listed)
    again = client.get(f"/api/runs/{rid}").json()
    assert again["decision"] == out["decision"]
    assert client.get("/api/runs/does-not-exist").status_code == 404
    unsaved = client.post("/api/verify", json={**q, "save": False}).json()
    assert "run_id" not in unsaved


def test_result_carries_timings_explanation_and_provenance(client):
    r = client.post("/api/verify", json={"crop": "Rice", "state": "Punjab", "season": "Kharif", "year": 2012, "save": False}).json()
    assert {"yield_prediction", "historical", "crop_requirement", "weather", "soil", "total"} <= set(r["timings_ms"])
    groups = {g["group"] for g in r["what_moved"]}
    if r["model_version"] in ("2.2", "2.3"):       # weather-free predictor: only history inputs can move the prediction
        assert "recent_yields" in groups and not ({"weather", "soil"} & groups)
    else:
        assert {"weather", "recent_yields", "soil"} <= groups
    assert r["provenance"]["model_sha256"] and r["provenance"]["config_sha256"]
    m = client.get("/api/meta").json()
    assert "Punjab" in m["state_locations"]
