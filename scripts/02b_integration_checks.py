"""Phase 2 - integration and leakage diagnostics on the integrated dataset.

Writes reports/tables/p2_integration_checks.json and p2_*.csv. Read-only with respect to data/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.data.integrate import load_imd_state, MONTHS  # noqa: E402

T = C.REPORTS / "tables"


def detrended_anomaly(df: pd.DataFrame) -> pd.Series:
    ly = np.log(df["yield_t_ha"])

    def f(s):
        if len(s) < 6:
            return pd.Series(np.nan, index=s.index)
        x = np.arange(len(s))
        return s - np.polyval(np.polyfit(x, s.to_numpy(), 1), x)
    return ly.groupby([df["crop"], df["state"], df["season"]], group_keys=False).apply(f)


def main():
    d = pd.read_csv(C.INTEGRATED)
    out: dict = {}

    # 1. yield definition and units
    recomputed = d["production_t"] / d["area_ha"]
    out["yield_recompute_max_abs_diff_t_ha"] = float((recomputed - d["yield_t_ha"]).abs().max())
    out["records"] = len(d)
    out["duplicate_keys"] = int(d.duplicated(["crop", "state", "season", "year"]).sum())
    out["missing_by_column"] = {k: int(v) for k, v in d.isna().sum().items() if v > 0}

    # 2. Rabi year alignment: which rainfall window tracks Rabi yield anomalies?
    imd, _ = load_imd_state()
    cur = imd.set_index(["state", "year"])["RB"]
    prev = imd.assign(year=imd["year"] + 1).set_index(["state", "year"])["RB"]
    r = d[d["window"] == "RB"].copy()
    r["anom"] = detrended_anomaly(r)
    res = {}
    for name, ser in [("oct_Y_to_mar_Y+1 (used)", cur), ("oct_Y-1_to_mar_Y (shifted)", prev)]:
        x = np.log(np.array([ser.get(k, np.nan) for k in zip(r["state"], r["year"])], dtype=float))
        t = pd.DataFrame({"st": r["state"].to_numpy(), "x": x, "a": r["anom"].to_numpy()}).dropna()
        t["xz"] = t.groupby("st")["x"].transform(lambda s: (s - s.mean()) / s.std())
        res[name] = {"n": int(len(t)), "corr": round(float(t["xz"].corr(t["a"])), 3)}
    k = d[d["window"] == "KH"].copy()
    k["anom"] = detrended_anomaly(k)
    res["kharif_jun_sep_Y (used)"] = {"n": int(k["anom"].notna().sum()),
                                      "corr": round(float(k["rain_dep_pct"].corr(k["anom"])), 3)}
    out["season_alignment_check"] = res

    # 3. Telangana / Andhra Pradesh boundaries in the district file
    apy = pd.read_csv(C.APY_DISTRICT)
    apy["State_Name"] = apy["State_Name"].astype(str).str.strip()
    apy["District_Name"] = apy["District_Name"].astype(str).str.strip()
    tel = apy[apy["State_Name"] == "Telangana"]
    ap = apy[apy["State_Name"] == "Andhra Pradesh"]
    out["telangana"] = {
        "telangana_years": [int(tel["Crop_Year"].min()), int(tel["Crop_Year"].max())],
        "telangana_districts_by_year": {int(k): int(v) for k, v in tel.groupby("Crop_Year")["District_Name"].nunique().items()},
        "andhra_districts_by_year": {int(k): int(v) for k, v in ap.groupby("Crop_Year")["District_Name"].nunique().items()},
        "district_name_overlap": sorted(set(tel["District_Name"]) & set(ap["District_Name"])),
    }

    # 4. IMD aggregation sensitivity: simple mean of sub-divisions vs each sub-division alone
    st = C.states_config()
    raw = pd.read_csv(C.IMD_SUBDIV)
    raw["KH"] = raw[["JUN", "JUL", "AUG", "SEP"]].sum(axis=1, min_count=4)
    rows = []
    for state, subs in st["imd_subdivisions"].items():
        if len(subs) < 2:
            continue
        sub = raw[raw["SUBDIVISION"].isin(subs)]
        norm = sub[(sub.YEAR >= 1961) & (sub.YEAR <= 2010)].groupby("SUBDIVISION")["KH"].mean()
        piv = sub[(sub.YEAR >= 1997) & (sub.YEAR <= 2014)].pivot(index="YEAR", columns="SUBDIVISION", values="KH")
        dep_each = 100 * (piv / norm - 1)
        dep_mean = 100 * (piv.mean(axis=1) / norm.mean() - 1)
        spread = dep_each.max(axis=1) - dep_each.min(axis=1)
        cat = lambda v: np.select([v <= -60, v <= -20, v < 20, v < 60], ["large deficient", "deficient", "normal", "excess"], "large excess")
        cat_mean = cat(dep_mean.to_numpy())
        disagree = np.mean([len(set(cat(dep_each.loc[y].to_numpy())) | {cat_mean[i]}) > 1 for i, y in enumerate(piv.index)])
        rows.append({"state": state, "n_subdivisions": len(subs), "kharif_departure_spread_pp_median": round(float(spread.median()), 1),
                     "kharif_departure_spread_pp_max": round(float(spread.max()), 1),
                     "share_years_imd_category_differs_between_subdivisions": round(float(disagree), 2)})
    imd_sens = pd.DataFrame(rows).sort_values("kharif_departure_spread_pp_median", ascending=False)
    imd_sens.to_csv(T / "p2_imd_aggregation_sensitivity.csv", index=False)
    out["imd_aggregation_states"] = len(imd_sens)

    # 5. Representativeness of the sampling points
    soil = pd.read_csv(C.SOILGRIDS)
    sp = soil.groupby("state").agg(points=("phh2o", "size"), ph_range=("phh2o", lambda s: s.max() - s.min()),
                                   soc_range_g_kg=("soc", lambda s: s.max() - s.min())).reset_index()
    sp.to_csv(T / "p2_soil_point_spread.csv", index=False)
    out["soil_points_per_state"] = sp["points"].value_counts().sort_index().to_dict()
    agree = []
    for s, g in d[d["window"] == "KH"].drop_duplicates(["state", "year"]).groupby("state"):
        if len(g) >= 8:
            agree.append({"state": s, "n_years": len(g),
                          "corr_imd_vs_nasa_kharif_rain": round(float(np.log1p(g["rain_season_mm"]).corr(np.log1p(g["nasa_prec_season"]))), 2),
                          "median_ratio_nasa_over_imd": round(float((g["nasa_prec_season"] / g["rain_season_mm"]).median()), 2)})
    pd.DataFrame(agree).sort_values("corr_imd_vs_nasa_kharif_rain").to_csv(T / "p2_imd_nasa_agreement_by_state.csv", index=False)

    # 6. static / national inputs
    out["soil_values_constant_over_years"] = bool((d.groupby("state")["soil_ph"].nunique() <= 1).all())
    out["pesticides_constant_across_states_within_year"] = bool((d.groupby("year")["pesticides_national_t"].nunique() <= 1).all())

    (T / "p2_integration_checks.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "telangana"}, indent=1, default=str))


if __name__ == "__main__":
    main()
