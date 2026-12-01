"""The fetch scripts' aggregation rules reproduce the shipped raw files exactly (offline, from saved API answers)."""
import json
from pathlib import Path

import pytest

from pramana import config as C
from pramana.data import nasa_power as NP
from pramana.data import soilgrids as SG
from pramana.data.sampling_points import POINTS

FIX = Path(__file__).parent / "fixtures"


def shipped_line(path: Path, startswith: str) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(startswith):
            return line
    raise AssertionError(f"{startswith} not in {path.name}")


def test_nasa_power_rules_rebuild_the_shipped_row():
    if not C.NASA_POWER.exists():
        pytest.skip("raw NASA POWER file missing")
    fx = json.loads((FIX / "nasa_power_andhra_1995_1996.json").read_text())
    pts = [fx[f"{lat:g},{lon:g}"] for s, lat, lon, _, _ in POINTS if s == "Andhra Pradesh"]
    assert len(pts) == 2
    row = NP.csv_row("Andhra Pradesh", 1995, NP.state_values(pts, 1995))
    assert row == shipped_line(C.NASA_POWER, '"Andhra Pradesh",1995,')
    assert NP.csv_header() == C.NASA_POWER.read_text(encoding="utf-8").splitlines()[0]


def test_soilgrids_rules_rebuild_the_shipped_row():
    if not C.SOILGRIDS.exists():
        pytest.skip("raw SoilGrids file missing")
    # SoilGrids answer for (16.65, 80.75): raw means for 0-5, 5-15, 15-30 cm and each layer's d_factor
    raw = {"cec": ([203, 203, 197], 10), "clay": ([270, 275, 333], 10), "nitrogen": ([176, 120, 99], 100),
           "phh2o": ([65, 66, 66], 10), "sand": ([466, 456, 414], 10), "soc": ([203, 131, 72], 10)}
    bounds = [(0, 5), (5, 15), (15, 30)]
    response = {"properties": {"layers": [
        {"name": k, "unit_measure": {"d_factor": d},
         "depths": [{"range": {"top_depth": a, "bottom_depth": b}, "values": {"mean": v}} for (a, b), v in zip(bounds, vals)]}
        for k, (vals, d) in raw.items()]}}
    state, lat0, lon0, lat, lon = POINTS[0]
    row = SG.csv_row(state, lat0, lon0, lat, lon, SG.aggregate(response))
    assert row == C.SOILGRIDS.read_text(encoding="utf-8").splitlines()[1]
    assert SG.csv_header() == C.SOILGRIDS.read_text(encoding="utf-8").splitlines()[0]


def test_location_without_soil_data_is_detected():
    empty = {"properties": {"layers": [{"name": p, "unit_measure": {"d_factor": 10},
                                        "depths": [{"range": {"top_depth": 0, "bottom_depth": 5}, "values": {"mean": None}}]}
                                       for p in SG.PROPERTIES]}}
    assert SG.aggregate(empty) is None


def test_points_match_the_raw_files():
    import pandas as pd
    soil = pd.read_csv(C.SOILGRIDS)
    assert len(POINTS) == len(soil) == 53
    assert [p[0] for p in POINTS] == soil.state.tolist()
    nasa_states = pd.read_csv(C.NASA_POWER).state.unique().tolist()
    assert sorted(set(p[0] for p in POINTS)) == sorted(nasa_states)


def test_js_style_rounding():
    assert NP.fixed(0.125, 2) == "0.13"          # half away from zero, like JavaScript toFixed
    assert NP.fixed(12.7949999, 2) == "12.79"
    assert NP.fixed(-0.004, 2) == "-0.00"
