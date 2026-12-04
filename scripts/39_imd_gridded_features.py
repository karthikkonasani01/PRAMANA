"""Final validation cycle - IMD gridded rainfall and maximum temperature -> state x crop-season features (1997-2023).

Source (official): India Meteorological Department, Pune.
  Rainfall  0.25 deg daily gridded binary, 135 x 129, 6.5N-38.5N / 66.5E-100E, mm   (Pai et al. 2014, MAUSAM 65)
            https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html  (form rainfall.php, field rain=<year>)
  Tmax      1.0 deg daily gridded binary, 31 x 31, 7.5N-37.5N / 67.5E-97.5E, deg C  (Srivastava et al. 2009)
            https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html      (form maxtemp.php, field maxtemp=<year>)
The yearly files were downloaded and reduced in the browser (shell access to imdpune.gov.in is blocked here):
scripts/browser/imd_extract.js. SHA-256 and byte counts of every raw file: data/external/imd_gridded/imd_source_files_sha256.csv.

Cell -> state assignment: cell centre inside the DataMeet India state polygons (CC BY 4.0; not the official Survey of
India boundaries); states with < 2 cells also take cells whose centre lies within 0.72 grid steps of the polygon.
scripts/browser/build_cell_state_map.py -> data/external/imd_gridded/cell_state_map.json.

Per state and calendar year (means over the state's valid cells; rainfall < 0 treated as 0):
  JFM, AM (Apr-May), JJAS, OND rainfall totals (mm); JJAS longest run of days < 2.5 mm (dry spell, days) and rainy
  days (>= 2.5 mm, IMD rainy-day definition); mean Tmax JJAS and Feb-Mar; heat days: JJAS Tmax >= 35 C (rice
  anthesis threshold, Jagadish et al.), Feb-Mar Tmax >= 34 C (wheat, Lobell et al. 2012), Mar-May Tmax >= 40 C.

Crop-season alignment (configs/states.yaml windows):
  KH (Jun-Sep Y):      rain JJAS(Y); dry spell, rainy days, Tmax JJAS, heat days >= 35 of year Y
  RB (Oct Y-Mar Y+1):  rain OND(Y) + JFM(Y+1); Tmax Feb-Mar(Y+1); heat days >= 34 Feb-Mar(Y+1)
  SM (Mar-May Y):      rain AM(Y) only (March is not separable from JFM in the reduced file: documented approximation);
                       heat days >= 40 Mar-May(Y)
  AN (Jan-Dec Y):      rain JFM+AM+JJAS+OND(Y); Tmax JJAS; heat days >= 35
Normals: mean 1997-2017 (development years only) per state and window; departure % = 100 (x / normal - 1).

Availability: every value is known once the season has ended (IMD issues the gridded files with a lag of months);
the verifier runs after the season (it checks a predicted or submitted yield), so no information after the
verification date is used. These features are NOT available at sowing and are not used by the predictor.
Output: data/external/imd_gridded/imd_state_season_features.csv and reports/tables/final/imd_vs_subdivision.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "external" / "imd_gridded"
OUT = ROOT / "reports" / "tables" / "final"
FIELDS = ["JFM", "AM", "JJAS", "OND", "dry_spell", "rainy_days", "tmax_jjas", "tmax_fm", "hd35_jjas", "hd34_fm", "hd40_mam"]
NORMAL_YEARS = range(1997, 2018)


def load_state_year() -> pd.DataFrame:
    states = json.loads((D / "cell_state_map.json").read_text())["states"]
    rows = []
    for line in (D / "imd_gridded_state_year_compact.txt").read_text().strip().split("\n"):
        y, rest = line.split("|")
        for s, rec in enumerate(rest.split(";")):
            vals = [float(v) if v != "" else np.nan for v in rec.split(",")]
            rows.append({"state": states[s], "year": int(y), **dict(zip(FIELDS, vals))})
    return pd.DataFrame(rows)


def season_features(sy: pd.DataFrame) -> pd.DataFrame:
    nxt = sy.copy()
    nxt["year"] -= 1                          # values of Y+1 attached to crop year Y
    m = sy.merge(nxt[["state", "year", "JFM", "tmax_fm", "hd34_fm"]].rename(
        columns={"JFM": "JFM_next", "tmax_fm": "tmax_fm_next", "hd34_fm": "hd34_next"}), on=["state", "year"], how="left")
    out = []
    for w in ("KH", "RB", "SM", "AN"):
        t = m[["state", "year"]].copy()
        t["window"] = w
        if w == "KH":
            t["imd_rain_mm"] = m["JJAS"]; t["imd_dry_spell"] = m["dry_spell"]; t["imd_rainy_days"] = m["rainy_days"]
            t["imd_tmax"] = m["tmax_jjas"]; t["imd_heat_days"] = m["hd35_jjas"]
        elif w == "RB":
            t["imd_rain_mm"] = m["OND"] + m["JFM_next"]; t["imd_dry_spell"] = np.nan; t["imd_rainy_days"] = np.nan
            t["imd_tmax"] = m["tmax_fm_next"]; t["imd_heat_days"] = m["hd34_next"]
        elif w == "SM":
            t["imd_rain_mm"] = m["AM"]; t["imd_dry_spell"] = np.nan; t["imd_rainy_days"] = np.nan
            t["imd_tmax"] = np.nan; t["imd_heat_days"] = m["hd40_mam"]
        else:
            t["imd_rain_mm"] = m[["JFM", "AM", "JJAS", "OND"]].sum(axis=1, min_count=4)
            t["imd_dry_spell"] = m["dry_spell"]; t["imd_rainy_days"] = m["rainy_days"]
            t["imd_tmax"] = m["tmax_jjas"]; t["imd_heat_days"] = m["hd35_jjas"]
        out.append(t)
    f = pd.concat(out, ignore_index=True)
    base = f[f["year"].isin(NORMAL_YEARS)].groupby(["state", "window"])
    norm = base[["imd_rain_mm", "imd_heat_days", "imd_dry_spell", "imd_tmax"]].mean().add_suffix("_normal").reset_index()
    f = f.merge(norm, on=["state", "window"], how="left")
    f["imd_rain_dep_pct"] = 100.0 * (f["imd_rain_mm"] / f["imd_rain_mm_normal"].where(f["imd_rain_mm_normal"] > 0) - 1.0)
    f["imd_heat_anom"] = f["imd_heat_days"] - f["imd_heat_days_normal"]
    f["imd_dry_anom"] = f["imd_dry_spell"] - f["imd_dry_spell_normal"]
    f["imd_tmax_anom"] = f["imd_tmax"] - f["imd_tmax_normal"]
    return f[f["year"].between(1997, 2023)].reset_index(drop=True)


def compare_subdivision(f: pd.DataFrame) -> pd.DataFrame:
    """Agreement of the gridded seasonal rainfall with the subdivision series used so far (development panel)."""
    p = pd.read_csv(ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz")
    p = p[["state", "year", "window", "rain_season_mm"]].drop_duplicates(["state", "year", "window"]).dropna()
    m = p.merge(f[["state", "year", "window", "imd_rain_mm"]], on=["state", "year", "window"]).dropna()
    rows = []
    for (w,), g in m.groupby(["window"]):
        r = np.corrcoef(g["rain_season_mm"], g["imd_rain_mm"])[0, 1]
        within = []
        for s, h in g.groupby("state"):
            if len(h) >= 8 and h["rain_season_mm"].std() > 0:
                within.append(np.corrcoef(h["rain_season_mm"], h["imd_rain_mm"])[0, 1])
        rows.append({"window": w, "n": len(g), "pearson_r_all": r, "median_within_state_r": float(np.median(within)),
                     "median_ratio_gridded_to_subdivision": float((g["imd_rain_mm"] / g["rain_season_mm"]).median())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sy = load_state_year()
    f = season_features(sy)
    f.to_csv(D / "imd_state_season_features.csv", index=False, float_format="%.4f")
    c = compare_subdivision(f)
    c.to_csv(OUT / "imd_vs_subdivision.csv", index=False)
    print(f.groupby("window")[["imd_rain_mm", "imd_heat_days"]].count().to_string())
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
