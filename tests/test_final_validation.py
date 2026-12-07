"""Final validation cycle: data integrity of the new official extracts, leakage guards and regression protection."""
from __future__ import annotations

import hashlib
import json
import warnings
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "external"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_imd_extract_and_source_list_hashes():
    assert sha(D / "imd_gridded" / "imd_source_files_sha256.csv") == \
        "f22bfe9632cfa11954298a4c6bbd3b18912f089677781ae95f238c88126793f0"
    lines = (D / "imd_gridded" / "imd_gridded_state_year_compact.txt").read_text().strip().split("\n")
    assert [int(l.split("|")[0]) for l in lines] == list(range(1997, 2025))
    known = {1997: "a600f6322fc8", 2018: "600344cdc42c", 2022: "fcba5b617fcd", 2024: "a70e329e3818"}
    for l in lines:
        y = int(l[:4])
        if y in known:
            assert hashlib.sha256(l.encode()).hexdigest()[:12] == known[y]
    src = pd.read_csv(D / "imd_gridded" / "imd_source_files_sha256.csv", header=None)
    assert len(src) == 28 and set(src[3]) <= {25425900, 25495560}      # 365 / 366 days x 135 x 129 x float32


def test_imd_normals_use_development_years_only():
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("s39", ROOT / "scripts" / "39_imd_gridded_features.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sy = m.load_state_year()
    f1 = m.season_features(sy)
    sy2 = sy.copy()
    # change data of crop years >= 2018 only (Jan-Mar 2018 belongs to the 2017 Rabi crop year)
    sy2.loc[sy2.year >= 2018, ["JJAS", "OND", "AM"]] *= 3.0
    sy2.loc[sy2.year >= 2019, ["JFM"]] *= 3.0
    f2 = m.season_features(sy2)
    a = f1[f1.year <= 2016].sort_values(["state", "year", "window"])["imd_rain_mm_normal"].to_numpy()
    b = f2[f2.year <= 2016].sort_values(["state", "year", "window"])["imd_rain_mm_normal"].to_numpy()
    assert np.allclose(a, b, equal_nan=True)                                    # normals unaffected by later years


def test_rabi_window_uses_next_years_january_to_march():
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("s39", ROOT / "scripts" / "39_imd_gridded_features.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sy = m.load_state_year()
    f = m.season_features(sy).set_index(["state", "year", "window"])
    s = sy.set_index(["state", "year"])
    st = "Punjab"
    assert f.loc[(st, 2010, "RB"), "imd_rain_mm"] == pytest.approx(s.loc[(st, 2010), "OND"] + s.loc[(st, 2011), "JFM"])
    assert f.loc[(st, 2010, "KH"), "imd_rain_mm"] == pytest.approx(s.loc[(st, 2010), "JJAS"])


def test_upag_transfer_hash_and_compatibility_rule():
    assert sha(D / "upag" / "upag_yield_kg_ha.txt") == "294122b3a4d8ee442e7e16f5b0e1e15e4c141a0f986db797b7c4e83115d121eb"
    s = pd.read_csv(ROOT / "reports" / "tables" / "final" / "upag_compatibility_series.csv")
    c = s[s.compatible]
    assert len(c) == 66
    assert (c.overlap >= 3).all() and (c.median_abs_log_ratio <= 0.05).all() and (c.max_abs_log_ratio <= 0.15).all()
    assert not s[s.season.isin(["Autumn", "Winter"])].compatible.any()


def test_selection_retains_v23_and_was_made_on_development_years():
    sel = json.loads((ROOT / "reports" / "tables" / "final" / "selection.json").read_text())
    assert sel["chosen_on_development"] == "V3" and sel["adopted"] == "V3"
    assert not any(sel["development_qualified"].values())
    dev = pd.read_csv(ROOT / "reports" / "tables" / "final" / "dev_cases.csv.gz")
    assert dev.year.between(2008, 2017).all()


def test_v3_refit_reproduces_frozen_v23_risk_ranking():
    b = pd.read_csv(ROOT / "reports" / "tables" / "final" / "bench_cases.csv.gz")
    b = b[b.candidate == "V3"]
    f = pd.read_csv(ROOT / "reports" / "tables" / "v23_regression" / "cases_model_predictions.csv.gz")
    f = f[f.candidate == "v2.3 (frozen engine)"]
    m = b.merge(f, on=["state", "crop", "season", "year"], suffixes=("", "_f"))
    assert len(m) == 1020 and np.abs(m["raw"] - m["risk_uncalibrated"]).max() < 1e-9


def test_frozen_release_files_unchanged():
    fz = json.loads((ROOT / "FREEZE_release_v23.json").read_text())["sha256"]
    # Not redistributed in the public repository (licence unverified); checked when downloaded (data/raw/SOURCES.md).
    restricted = ("data/raw/base_kaggle/", "data/raw/ecocrop/")
    for f, h in fz.items():
        if f.startswith(("models/", "configs/", "pramana/")) or f.startswith("data/"):
            if f.startswith(restricted) and not (ROOT / f).exists():
                warnings.warn(f"restricted file not present, checksum not checked: {f}")
                continue
            assert sha(ROOT / f) == h, f


def test_independent_evaluation_was_preregistered():
    """the independent-test script and the selection existed at the pre-registration tag."""
    try:
        files = subprocess.run(["git", "ls-tree", "-r", "--name-only", "final-validation-prereg"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history not available")
    assert "scripts/43_independent_2023_2024.py" in files and "reports/tables/final/selection.json" in files
    assert "reports/tables/final/independent_verification.csv" not in files
