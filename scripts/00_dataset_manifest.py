"""Stage 0 - dataset manifest, data dictionary and checksum verification.

  python scripts/00_dataset_manifest.py           # write reports/DATASET_MANIFEST.csv + DATA_DICTIONARY.csv
  python scripts/00_dataset_manifest.py --check   # only verify raw-file checksums against the manifest

The manifest records, for every file in data/raw and data/processed: SHA-256, rows, columns,
missing cells, duplicate rows, and coverage (years / regions / crops where the columns exist).
Provenance classes and sources are kept in PROVENANCE below (from data/raw/SOURCES.md).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana import config as C  # noqa: E402

MANIFEST = C.REPORTS / "DATASET_MANIFEST.csv"
DICTIONARY = C.REPORTS / "DATA_DICTIONARY.csv"

# file -> (dataset, publisher, nature of the values)
PROVENANCE = {
    "data/raw/base_kaggle/yield_df.csv": ("Kaggle Crop Yield Prediction Dataset (patelris), merged table", "Kaggle user patelris; values from FAOSTAT and World Bank", "derived compilation of reported statistics"),
    "data/raw/base_kaggle/yield.csv": ("Kaggle Crop Yield Prediction Dataset (patelris), FAOSTAT yield table", "FAOSTAT via Kaggle", "reported official statistics (national)"),
    "data/raw/base_kaggle/pesticides.csv": ("Kaggle Crop Yield Prediction Dataset (patelris), FAOSTAT pesticides table", "FAOSTAT via Kaggle", "reported official statistics (national)"),
    "data/raw/base_kaggle/rainfall.csv": ("Kaggle Crop Yield Prediction Dataset (patelris), World Bank rainfall table", "World Bank via Kaggle", "long-term average (constant per country)"),
    "data/raw/base_kaggle/temp.csv": ("Kaggle Crop Yield Prediction Dataset (patelris), temperature table", "station temperature compilation via Kaggle", "station observations"),
    "data/raw/district_apy/crop_production_district.csv": ("District-wise season-wise crop production statistics (APY)", "Directorate of Economics & Statistics, MoA&FW, Govt. of India (data.gov.in)", "reported official statistics (district)"),
    "data/raw/imd_rainfall/subdiv_rainfall_1901_2015.csv": ("Sub-divisional monthly rainfall 1901-2015", "India Meteorological Department (data.gov.in)", "gauge-based observations (area-averaged)"),
    "data/raw/imd_rainfall/district_rainfall_normal.csv": ("District-wise rainfall normal", "India Meteorological Department (data.gov.in)", "climatological normal from gauge observations"),
    "data/raw/ecocrop/EcoCrop_DB.csv": ("FAO ECOCROP crop requirements database", "FAO (GitHub mirror OpenCLIM/ecocrop)", "expert-compiled database"),
    "data/raw/nasa_power/nasa_power_state_season_1995_2015.csv": ("NASA POWER monthly point data, aggregated to state x season", "NASA Langley Research Center POWER project", "reanalysis / satellite-derived estimates (derived aggregation)"),
    "data/raw/soilgrids/soilgrids_points_0_30cm.csv": ("ISRIC SoilGrids 2.0 point queries, 0-30 cm", "ISRIC - World Soil Information", "machine-learning modelled soil map (not measurements)"),
    "data/processed/pramana_state_dataset.csv": ("PRAMANA integrated state x crop x season x year dataset", "this project (scripts/02_build_dataset.py)", "derived"),
    "data/processed/apy_implausible_records.csv": ("State records outside plausible yield limits", "this project (pramana/data/integrate.py)", "derived"),
}

# column -> (unit, description, source, nature)
DICT = {
    "state": ("", "Indian state / UT (APY spelling)", "APY", "key"),
    "crop": ("", "One of 8 crops (APY names mapped)", "APY", "key"),
    "season": ("", "APY season (Kharif, Rabi, Summer, Whole Year, Autumn, Winter)", "APY", "key"),
    "window": ("", "Weather window aligned to the season: KH Jun-Sep Y, RB Oct Y-Mar Y+1, SM Mar-May Y, AN Jan-Dec Y", "configs/states.yaml", "derived"),
    "year": ("crop year", "APY Crop_Year Y = agricultural year Y-Y+1", "APY", "key"),
    "split": ("", "train 1997-2009, validation 2010-11, test 2012-14 (fixed v1 benchmark)", "configs/states.yaml", "derived"),
    "yield_t_ha": ("t/ha", "State yield = sum of district production / sum of district area (TARGET)", "APY", "reported official statistic"),
    "area_ha": ("ha", "Sum of district area", "APY", "reported official statistic"),
    "production_t": ("t", "Sum of district production", "APY", "reported official statistic"),
    "n_districts": ("count", "Districts reporting the crop-season in that year", "APY", "derived"),
    "rain_season_mm": ("mm", "IMD rainfall summed over the season window, mean of the state's sub-divisions", "IMD", "gauge-based observation"),
    "rain_annual_mm": ("mm", "IMD calendar-year rainfall (base-paper style input)", "IMD", "gauge-based observation"),
    "rain_annual_partial": ("0/1", "1 if a sub-division's annual total is missing, so rain_annual_mm averages fewer sub-divisions than the season totals", "IMD", "derived flag"),
    "rain_normal_mm": ("mm", "Mean window rainfall 1961-2010 (IMD LPA period)", "IMD", "climatological normal"),
    "rain_normal_sd": ("mm", "SD of window rainfall 1961-2010", "IMD", "climatological statistic"),
    "rain_dep_pct": ("%", "100 x (rain_season / rain_normal - 1)", "IMD", "derived"),
    "t2m": ("deg C", "Mean 2 m air temperature over the window", "NASA POWER T2M", "reanalysis estimate"),
    "tmax": ("deg C", "Mean of monthly maxima (KH Jun-Sep; RB Feb-Mar Y+1; SM Mar-May)", "NASA POWER T2M_MAX", "reanalysis estimate"),
    "tmin_winter": ("deg C", "Lowest monthly minimum Dec Y-Feb Y+1", "NASA POWER T2M_MIN", "reanalysis estimate"),
    "rh": ("%", "Mean relative humidity at 2 m", "NASA POWER RH2M", "reanalysis estimate"),
    "srad": ("MJ/m2/day", "All-sky surface shortwave radiation", "NASA POWER ALLSKY_SFC_SW_DWN", "satellite-derived estimate"),
    "gwr": ("0-1", "Root-zone soil wetness", "NASA POWER GWETROOT", "model estimate (not measured moisture)"),
    "nasa_prec_season": ("mm", "NASA precipitation over the window (cross-check of IMD)", "NASA POWER PRECTOTCORR", "satellite/reanalysis estimate"),
    "t2m_annual": ("deg C", "Calendar-year mean temperature (base-paper style input)", "NASA POWER T2M", "reanalysis estimate"),
    "soil_ph": ("pH (H2O)", "Mean of 1-3 points, 0-30 cm, STATIC over years", "SoilGrids phh2o", "modelled map value"),
    "soil_oc_pct": ("%", "Soil organic carbon (SoilGrids soc g/kg / 10), static", "SoilGrids soc", "modelled map value"),
    "soil_n_g_kg": ("g/kg", "TOTAL nitrogen, static - not plant-available N", "SoilGrids nitrogen", "modelled map value"),
    "soil_clay_pct": ("%", "Clay content, static", "SoilGrids clay", "modelled map value"),
    "soil_sand_pct": ("%", "Sand content, static", "SoilGrids sand", "modelled map value"),
    "soil_cec": ("cmol(+)/kg", "Cation exchange capacity, static", "SoilGrids cec", "modelled map value"),
    "soil_points": ("count", "Number of SoilGrids points averaged", "sampling_points.py", "derived"),
    "pesticides_national_t": ("t active ingredient", "NATIONAL pesticide use of year Y - same for every state; not known at prediction time", "FAOSTAT via Kaggle", "reported national statistic"),
    "lag1_log": ("log t/ha", "Log yield of the latest earlier year (<= 3 years back); fallback mean3 -> training crop mean", "APY", "derived (earlier years only)"),
    "mean3_log": ("log t/ha", "Mean log yield of the last 3 earlier records (within 5 years); fallback training crop mean", "APY", "derived (earlier years only)"),
    "n_prev": ("count", "Earlier records within 5 years", "APY", "derived"),
    "district_log": ("log t/ha", "Bottom-up expectation from district trends and last year's area shares (years < Y)", "APY district", "derived (earlier years only)"),
    "trend_log": ("log t/ha", "Theil-Sen extrapolation of the last <= 8 earlier log yields (>= 5 points), else mean3 (v2)", "APY", "derived (earlier years only)"),
    "sd_log": ("log t/ha", "SD of the last <= 5 earlier log yields (>= 3 points), else empty (v2)", "APY", "derived (earlier years only)"),
    "lag1_log_missing": ("0/1", "1 if lag1 used a fallback", "", "flag"),
    "mean3_log_missing": ("0/1", "1 if mean3 used a fallback", "", "flag"),
    "district_log_missing": ("0/1", "1 if district expectation used a fallback", "", "flag"),
    "record_issue": ("text", "District-level reason the official state record is doubtful (empty if none)", "pramana/data/district.py", "derived diagnostic"),
    "record_category": ("", "consistent record / real season event / record problem", "pramana/data/district.py", "derived diagnostic"),
    "record_trusted": ("bool", "False if record_category is 'record problem'", "pramana/data/district.py", "derived diagnostic"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def coverage(df: pd.DataFrame) -> dict:
    out = {}
    for col in ("year", "Year", "YEAR", "Crop_Year"):
        if col in df:
            out["years"] = f"{int(df[col].min())}-{int(df[col].max())}"
            break
    for col, key in (("state", "regions"), ("State_Name", "regions"), ("SUBDIVISION", "regions"), ("Area", "regions"),
                     ("STATE_UT_NAME", "regions")):
        if col in df and "regions" not in out:
            out["regions"] = int(df[col].nunique())
    for col in ("crop", "Crop", "Item"):
        if col in df:
            out["crops"] = int(df[col].nunique())
            break
    return out


def build():
    rows = []
    for rel, (name, pub, nature) in PROVENANCE.items():
        p = ROOT / rel
        if not p.exists():
            rows.append({"file": rel, "dataset": name, "status": "MISSING"})
            continue
        try:
            df = pd.read_csv(p, low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(p, low_memory=False, encoding="latin-1")
        cov = coverage(df)
        rows.append({"file": rel, "dataset": name, "publisher": pub, "nature": nature, "sha256": sha256(p),
                     "bytes": p.stat().st_size, "rows": len(df), "columns": df.shape[1],
                     "missing_cells": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()),
                     "years": cov.get("years", ""), "regions": cov.get("regions", ""), "crops": cov.get("crops", ""),
                     "status": "present"})
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)

    d = pd.read_csv(C.INTEGRATED)
    drows = []
    for col in d.columns:
        unit, desc, src, nat = DICT.get(col, ("", "UNDOCUMENTED", "", ""))
        s = d[col]
        drows.append({"column": col, "dtype": str(s.dtype), "unit": unit, "description": desc, "source": src,
                      "nature": nat, "missing": int(s.isna().sum()),
                      "min": s.min() if s.dtype.kind in "if" else "", "max": s.max() if s.dtype.kind in "if" else "",
                      "n_unique": int(s.nunique())})
    pd.DataFrame(drows).to_csv(DICTIONARY, index=False)
    print(pd.DataFrame(rows)[["file", "rows", "columns", "missing_cells", "duplicate_rows", "years", "regions", "crops"]].to_string(index=False))
    undoc = [r["column"] for r in drows if r["description"] == "UNDOCUMENTED"]
    print("undocumented columns:", undoc)


def check() -> int:
    m = pd.read_csv(MANIFEST)
    bad = 0
    for r in m.itertuples():
        if not r.file.startswith("data/raw/"):
            continue
        p = ROOT / r.file
        ok = p.exists() and sha256(p) == r.sha256
        bad += not ok
        print(("OK      " if ok else "CHANGED ") + r.file)
    print("all raw files match the manifest" if not bad else f"{bad} raw file(s) differ from the manifest")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sys.exit(1 if check() else 0) if a.check else build()
