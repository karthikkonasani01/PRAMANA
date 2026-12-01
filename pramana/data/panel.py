"""v2.2 state x crop x season x year panel, 1997 onward.

* 1997-2014: the project's integrated dataset (data/processed/pramana_state_dataset.csv).
* 2015 onward: India Data Portal APY district records (DES) aggregated to state, with exactly the filters of
  scripts/12_untouched_2015_2017.py (minimum area, plausible yield range, project states).
* Rainfall: IMD sub-division series (released to 2017). Where it does not exist (Rabi 2017 needs Jan-Mar 2018;
  every season from 2018) rainfall is left MISSING and ``rain_missing`` = 1. Nothing is imputed.
* History features (lag1, mean3, district expectation, trend, sd) are recomputed over the whole panel from earlier
  years only; the district expectation of 1997-2014 rows uses the project district file (identical to v2.1).

``mask_unverified`` implements the v2.2 primary configuration: NASA POWER weather and SoilGrids soil, whose
provenance could not be independently verified (FINAL_DATASET_VERIFICATION.md), are set to missing so that no
model, agent or threshold can use them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pramana import config as C

EXT = C.ROOT / "data" / "external"
NASA_COLS = ["t2m", "tmax", "tmin_winter", "rh", "srad", "gwr", "nasa_prec_season", "t2m_annual"]
SOIL_COLS = ["soil_ph", "soil_oc_pct", "soil_n_g_kg", "soil_clay_pct", "soil_sand_pct", "soil_cec", "soil_points"]
KEYS = ["state", "crop", "season", "year"]


def _state_name(s: str) -> str:
    s = s.replace(" And ", " and ")
    return {"The Dadra and Nagar Haveli and Daman and Diu": "Dadra and Nagar Haveli"}.get(s, s)


def idp_frames(extracts: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """State records and district records from one or more IDP extract CSVs."""
    crops = C.crop_config()["crops"]
    x = pd.concat([pd.read_csv(p) for p in extracts], ignore_index=True)
    x["state"] = x["state_name"].map(_state_name)
    x = x.dropna(subset=["production"])
    x = x[x["area"] > 0]
    dist = (x.groupby(["state", "crop", "season", "district_name", "year"], as_index=False)[["area", "production"]].sum()
            .rename(columns={"district_name": "district", "area": "area_ha", "production": "production_t"}))
    dist["yield_t_ha"] = dist["production_t"] / dist["area_ha"]
    dist["ceiling"] = dist["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"])
    dist["plausible_min"] = dist["crop"].map(lambda c: crops[c]["plausible_min_t_ha"])
    g = (x.groupby(KEYS).agg(area_ha=("area", "sum"), production_t=("production", "sum"),
                             n_districts=("district_name", "nunique")).reset_index())
    g["yield_t_ha"] = g["production_t"] / g["area_ha"]
    return g, dist


def build_panel(last_year: int = 2017, extracts: list | None = None) -> pd.DataFrame:
    from pramana.data.integrate import (_nasa_aligned, add_history_features, load_imd_state, load_nasa,
                                        load_pesticides_india, load_soil_state, season_window)
    from pramana.models.forecasters import add_history_stats

    crops = C.crop_config()["crops"]
    st = C.states_config()
    d = pd.read_csv(C.INTEGRATED)
    extracts = extracts or [EXT / "idp_apy_8crops_1997_2017.csv"]
    idp, idp_dist = idp_frames(extracts)

    new = idp[(idp["year"] >= 2015) & (idp["year"] <= last_year)].copy()
    new = new[new["area_ha"] >= st["min_area_ha"]]
    lo = new["crop"].map(lambda c: crops[c]["plausible_min_t_ha"])
    hi = new["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"])
    new = new[(new.yield_t_ha >= lo) & (new.yield_t_ha <= hi)].copy()
    new["window"] = [season_window(c, s) for c, s in zip(new["crop"], new["season"])]
    new = new[new["state"].isin(d["state"].unique())]

    imd, normals = load_imd_state(EXT / "raw" / "Sub_Division_IMD_2017.csv")
    imd_long = imd.melt(id_vars=["state", "year"], value_vars=["KH", "RB", "SM", "AN"], var_name="window",
                        value_name="rain_season_mm")
    new = new.merge(imd_long, on=["state", "year", "window"], how="left")
    new = new.merge(imd[["state", "year", "AN", "AN_partial"]].rename(
        columns={"AN": "rain_annual_mm", "AN_partial": "rain_annual_partial"}), on=["state", "year"], how="left")
    # Rabi of crop year Y uses Oct Y - Mar Y+1; the IMD release ends in Dec 2017 -> Rabi 2017 has no complete season
    new.loc[(new["window"] == "RB") & (new["year"] >= 2017), "rain_season_mm"] = np.nan
    nl = []
    for w in ["KH", "RB", "SM", "AN"]:
        t = normals[["state", f"{w}_mean", f"{w}_std"]].rename(columns={f"{w}_mean": "rain_normal_mm", f"{w}_std": "rain_normal_sd"})
        t["window"] = w
        nl.append(t)
    new = new.merge(pd.concat(nl), on=["state", "window"], how="left")
    new["rain_dep_pct"] = 100.0 * (new["rain_season_mm"] / new["rain_normal_mm"] - 1.0)
    nasa = load_nasa()
    new = new.merge(nasa, on=["state", "year"], how="left")
    al = pd.DataFrame([_nasa_aligned(r, w) if pd.notna(r.get("KH_T2M")) else {} for (_, r), w in
                       zip(new.iterrows(), new["window"])], index=new.index)
    for c in ["t2m", "tmax", "rh", "srad", "gwr", "nasa_prec_season"]:
        new[c] = al[c] if c in al else np.nan
    new["tmin_winter"] = new.get("RB_TMIN_DJF", np.nan)
    new["t2m_annual"] = new.get("AN_T2M", np.nan)
    new = new.drop(columns=[c for c in nasa.columns if c not in ("state", "year")])
    new = new.merge(load_soil_state(), on="state", how="left").merge(load_pesticides_india(), on="year", how="left")
    new["split"] = "new"
    new["record_category"], new["record_issue"], new["record_trusted"] = "", "", True

    base_cols = [c for c in d.columns if c in new.columns]
    comb = pd.concat([d[base_cols], new[base_cols]], ignore_index=True)
    # district expectation: <= 2014 rows exactly as in the v2.1 dataset (project district file); >= 2015 rows from
    # the IDP district records of all years (same district naming throughout), as in the v2.1 untouched test
    early = add_history_features(comb, district=None)
    late = add_history_features(comb, district=idp_dist[idp_dist["year"] <= last_year])
    comb = pd.concat([early[early["year"] <= 2014], late[late["year"] >= 2015]], ignore_index=True)
    comb = add_history_stats(comb)
    comb["rain_missing"] = comb["rain_dep_pct"].isna().astype(int)
    comb["source"] = np.where(comb["year"] <= 2014, "project APY (data.gov.in)", "India Data Portal APY (DES)")
    return comb.sort_values(KEYS).reset_index(drop=True)


def mask_unverified(df: pd.DataFrame) -> pd.DataFrame:
    """v2.2 primary configuration: drop NASA POWER and SoilGrids values (set to missing)."""
    out = df.copy()
    for c in NASA_COLS + SOIL_COLS:
        if c in out:
            out[c] = np.nan
    return out


def panel_district(last_year: int = 2017, extracts: list | None = None) -> pd.DataFrame:
    """District records for the Historical agent: project district file (<= 2014) + IDP districts (2015..last_year)."""
    from pramana.data.district import load_district
    proj = load_district()
    _, idp_dist = idp_frames(extracts or [EXT / "idp_apy_8crops_1997_2017.csv"])
    late = idp_dist[(idp_dist["year"] >= 2015) & (idp_dist["year"] <= last_year)]
    return pd.concat([proj[proj["year"] <= 2014], late[proj.columns.intersection(late.columns)]], ignore_index=True)
