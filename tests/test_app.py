"""The web application: database, API and the frozen v2.3 model behind it."""
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from pramana import config as C

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "pramana_v23.joblib").exists(), reason="models/pramana_v23.joblib missing")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("db") / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_file}"
    from pramana.web.app import app
    with TestClient(app) as c:
        yield c
    os.environ.pop("DATABASE_URL", None)


def test_health_reports_model_and_database(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["model_version"] == "2.3"
    assert h["database"]["records"] == 4770 and h["database"]["districts"] > 90000


def test_page_and_options(client):
    assert client.get("/").status_code == 200
    o = client.get("/api/options").json()
    assert len(o["states"]) == 32 and len(o["crops"]) == 8
    assert any(s["state"] == "Punjab" and s["crop"] == "Wheat" and 2020 in s["years"] for s in o["series"])


def test_series_comes_from_the_database(client):
    rows = client.get("/api/series", params={"state": "Punjab", "crop": "Wheat", "season": "Rabi"}).json()
    years = [r["year"] for r in rows]
    assert years == sorted(years) and 2020 in years and 2024 in years


EXPECTED = {"A typical record": "ACCEPT", "A typing error": "FLAG", "A correct official figure": "ACCEPT",
            "A risky prediction": "FLAG", "New data, 2023-24": "ACCEPT"}


def test_examples_give_the_expected_decisions(client):
    ex = client.get("/api/examples").json()
    assert {e["title"] for e in ex} == set(EXPECTED)
    for e in ex:
        r = client.post("/api/check", json={**e["request"], "save": False})
        assert r.status_code == 200, e["title"]
        assert r.json()["decision"] == EXPECTED[e["title"]], e["title"]


def test_check_is_saved_and_can_be_reopened(client):
    out = client.post("/api/check", json={"state": "Punjab", "crop": "Wheat", "season": "Rabi", "year": 2020}).json()
    assert out["check_id"] >= 1 and out["evidence"] and out["series"]
    lo, hi = out["prediction"]["low"], out["prediction"]["high"]
    assert lo < out["prediction"]["yield"] < hi
    again = client.get(f"/api/checks/{out['check_id']}").json()
    assert again["decision"] == out["decision"] and again["record"] == out["record"]
    assert client.get("/api/checks").json()[0]["id"] == out["check_id"]


def test_reported_value_wording(client):
    out = client.post("/api/check", json={"state": "Punjab", "crop": "Wheat", "season": "Rabi", "year": 2020,
                                          "submitted_yield": 48.7, "save": False}).json()
    assert out["mode"] == "submitted" and out["decision"] == "FLAG" and out["veto"]
    msgs = [i["message"] for a in out["evidence"] for i in a["items"]]
    assert not any(m.startswith("Predicted ") for m in msgs)
    assert out["risk"]["is_probability"] is False


def test_bad_requests(client):
    assert client.post("/api/check", json={"state": "Punjab", "crop": "Banana", "season": "Rabi", "year": 2020}).status_code == 404
    assert client.post("/api/check", json={"state": "Punjab", "crop": "Wheat", "season": "Rabi", "year": 2020,
                                           "submitted_yield": -1}).status_code == 422
    assert client.get("/api/checks/999999").status_code == 404


def test_app_reproduces_the_published_2018_2022_decisions(client):
    """The application must give exactly the decisions of the frozen v2.3 engine reported in the paper."""
    from pramana.web.app import service
    saved = pd.read_csv(C.REPORTS / "tables" / "v23_regression" / "cases_model_predictions.csv.gz", low_memory=False)
    saved = saved[saved["candidate"] == "v2.3 (frozen engine)"]
    svc, k, rows = service(), ["state", "crop", "season", "year"], []
    for y in range(2018, 2023):
        te = svc.records[svc.records.year == y]
        _, _, sc, _ = svc.score(te, y)
        rows.append(pd.DataFrame({**{c: te[c].to_numpy() for c in k}, "dec": sc["decision"].to_numpy(),
                                  "r": sc["risk"].to_numpy()}))
    m = pd.concat(rows).merge(saved[k + ["decision", "risk"]], on=k)
    assert len(m) == 1020
    assert (m["dec"] == m["decision"]).all()
    assert np.allclose(m["r"], m["risk"])
