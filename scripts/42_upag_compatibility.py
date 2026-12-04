"""Final validation cycle - are 2023-24 / 2024-25 official state yields (UPAg) compatible with the project's panel?

Source (official): Unified Portal for Agricultural Statistics (UPAg), Ministry of Agriculture & Farmers Welfare,
dashboard "APY Major States" (https://upag.gov.in/dash-reports/apymajorstates; data served by
https://dash.upag.gov.in/apymajorstates, source DA&FW), metric Yield in kg/ha, crops Rice, Wheat, Maize, Jowar,
Soybean, seasons Kharif / Rabi / Summer / Total, agricultural years 2018-19 .. 2024-25. Only the current year
(2026-27) is marked as an advance estimate on the dashboard. Retrieved in the browser on 2026-12-05 (scripts/browser/
upag_extract.js); SHA-256 of the transferred table: data/external/upag/SOURCE.md.

The panel (DES district APY aggregated to state, data/external/idp_apy_8crops_2018_2022.csv) is the reference. For
each (state, crop, panel season) the UPAg series is mapped (Kharif->Kharif, Rabi->Rabi, Summer->Summer,
Whole Year->Total; Autumn and Winter rice have no UPAg counterpart) and compared on 2018-2022.
A series is COMPATIBLE when >= 3 overlapping years, median |log ratio| <= 0.05 and max |log ratio| <= 0.15.
Only compatible series may supply 2023 / 2024 records for an independent evaluation. Potato, cassava and sweet potato
are not on the dashboard.
Outputs: data/external/upag/upag_state_yield_2018_2024.csv, reports/tables/final/upag_compatibility*.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
U = ROOT / "data" / "external" / "upag"
OUT = ROOT / "reports" / "tables" / "final"
CROP = {"Rice": "Rice", "Wheat": "Wheat", "Maize": "Maize", "Jowar": "Sorghum", "Soybean": "Soybean"}
SEASON = {"Kharif": "Kharif", "Rabi": "Rabi", "Summer": "Summer", "Whole Year": "Total"}


def load_upag() -> pd.DataFrame:
    rows = []
    for line in (U / "upag_yield_kg_ha.txt").read_text().strip().split("\n"):
        key, vals = line.split("#")
        crop, season, year = key.split("|")
        for kv in vals.split(","):
            s, v = kv.rsplit(":", 1)
            v = float(v) if v != "NaN" else np.nan
            rows.append({"crop": CROP[crop], "upag_season": season, "year": int(year), "state": s.replace("_", " "),
                         "upag_yield_t_ha": v / 1000 if v and v > 0 else np.nan})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    u = load_upag()
    u.to_csv(U / "upag_state_yield_2018_2024.csv", index=False)
    p = pd.read_csv(ROOT / "reports" / "tables" / "v22_final" / "cases_pred.csv.gz")[["state", "crop", "season", "year", "yield_t_ha"]]
    p = p[p["crop"].isin(CROP.values())].copy()
    p["upag_season"] = p["season"].map(SEASON)
    m = p.merge(u, on=["state", "crop", "upag_season", "year"], how="left")
    m["log_ratio"] = np.log(m["upag_yield_t_ha"] / m["yield_t_ha"])
    m.to_csv(OUT / "upag_compatibility_records.csv", index=False)
    s = m.groupby(["state", "crop", "season"]).agg(
        panel_years=("year", "size"), overlap=("log_ratio", lambda x: int(x.notna().sum())),
        median_abs_log_ratio=("log_ratio", lambda x: float(x.abs().median()) if x.notna().any() else np.nan),
        max_abs_log_ratio=("log_ratio", lambda x: float(x.abs().max()) if x.notna().any() else np.nan)).reset_index()
    s["upag_season"] = s["season"].map(SEASON)
    s["compatible"] = (s["overlap"] >= 3) & (s["median_abs_log_ratio"] <= 0.05) & (s["max_abs_log_ratio"] <= 0.15)
    s.to_csv(OUT / "upag_compatibility_series.csv", index=False)
    comp = s[s["compatible"]]
    new = comp.merge(u[u["year"].isin([2023, 2024])], on=["state", "crop", "upag_season"], how="left").dropna(subset=["upag_yield_t_ha"])
    new[["state", "crop", "season", "year", "upag_yield_t_ha"]].to_csv(U / "upag_compatible_2023_2024.csv", index=False)
    print(f"panel series (5 UPAg crops): {len(s)}; with UPAg overlap: {(s.overlap > 0).sum()}; compatible: {len(comp)}")
    print(f"records available: 2023 {int((new.year == 2023).sum())}, 2024 {int((new.year == 2024).sum())}")
    print(m["log_ratio"].abs().describe().round(4).to_string())
    print(s.groupby(["crop", "season"])["compatible"].agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
