"""Stage 2 - build the integrated state-level PRAMANA dataset.

Join keys (slide 9): crop - location (state) - year - season.

Sources
  data.gov.in district APY (1997-2014)  -> state x crop x season x year yield (t/ha)
  IMD sub-division monthly rainfall      -> season and annual rainfall + 1961-2010 normal
  NASA POWER (state cropland points)     -> season temperature, heat/cold extremes, humidity,
                                            solar radiation, root-zone soil wetness
  ISRIC SoilGrids (0-30 cm)              -> pH, organic carbon, total N, clay, sand, CEC
  FAO pesticides (from the base dataset) -> national pesticide use per year (base-paper input)

Every weather variable is aligned to the crop's own season window (configs/states.yaml):
a Rabi wheat record gets Oct-Mar weather, a Kharif rice record gets Jun-Sep weather.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pramana import config as C

CROP_MAP = {  # APY name -> PRAMANA name (the base paper's 8 crops)
    "Rice": "Rice", "Wheat": "Wheat", "Maize": "Maize", "Potato": "Potato",
    "Sweet potato": "Sweet potato", "Jowar": "Sorghum", "Soyabean": "Soybean", "Tapioca": "Cassava",
}
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# ----------------------------------------------------------------------------- APY
def load_apy_state(min_area_ha: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """District APY -> state x crop x season x year. Returns (clean, implausible)."""
    st = C.states_config()
    crops = C.crop_config()["crops"]
    min_area_ha = st["min_area_ha"] if min_area_ha is None else min_area_ha

    d = pd.read_csv(C.APY_DISTRICT)
    for col in ["State_Name", "District_Name", "Season", "Crop"]:
        d[col] = d[col].astype(str).str.strip()
    d = d[d["Crop"].isin(CROP_MAP)].copy()
    d["crop"] = d["Crop"].map(CROP_MAP)
    d = d.dropna(subset=["Production"])
    d = d[(d["Area"] > 0) & (d["Crop_Year"] <= 2014)]   # 2015 is only partly reported

    g = (d.groupby(["State_Name", "crop", "Season", "Crop_Year"])
           .agg(area_ha=("Area", "sum"), production_t=("Production", "sum"), n_districts=("District_Name", "nunique"))
           .reset_index()
           .rename(columns={"State_Name": "state", "Season": "season", "Crop_Year": "year"}))
    g["yield_t_ha"] = g["production_t"] / g["area_ha"]
    g = g[g["area_ha"] >= min_area_ha].reset_index(drop=True)

    lo = g["crop"].map(lambda c: crops[c]["plausible_min_t_ha"])
    hi = g["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"])
    bad = (g["yield_t_ha"] < lo) | (g["yield_t_ha"] > hi)
    implausible = g[bad].copy()
    implausible["reason"] = np.where(implausible["yield_t_ha"] > hi[bad], "above crop ceiling", "below plausible minimum")
    return g[~bad].reset_index(drop=True), implausible.reset_index(drop=True)


# ----------------------------------------------------------------------------- recent-yield features
HISTORY_COLS = ["lag1_log", "mean3_log", "n_prev", "district_log", "lag1_log_missing", "mean3_log_missing",
                "district_log_missing"]


def add_history_features(df: pd.DataFrame, district: pd.DataFrame | None = None) -> pd.DataFrame:
    """What a forecaster knows before the season ends: earlier official yields of the same crop, state and
    season, and the expectation built from the state's districts. Every value uses years BEFORE the record's
    year only (a 2013 forecast may use the published 2012 yield, never the 2013 one).

      lag1_log      log yield of the latest earlier year, if within 3 years
      mean3_log     mean log yield of the last 3 earlier records (within 5 years)
      n_prev        number of earlier records within 5 years
      district_log  log of the bottom-up district expectation (pramana/data/district.py)
    Missing values fall back to mean3_log, then to the crop's training-years mean; *_missing marks them."""
    from pramana.data.district import bottom_up_from_group, load_district
    d = df.sort_values(["crop", "state", "season", "year"]).copy()
    ly = np.log(d["yield_t_ha"])
    lag1, mean3, n_prev = {}, {}, {}
    for _, g in d.groupby(["crop", "state", "season"]):
        ys, ls = g["year"].to_numpy(), ly.loc[g.index].to_numpy()
        for i, idx in enumerate(g.index):
            prev = [(yy, l) for yy, l in zip(ys[:i], ls[:i]) if ys[i] - yy <= 5]
            lag1[idx] = prev[-1][1] if prev and ys[i] - prev[-1][0] <= 3 else np.nan
            mean3[idx] = float(np.mean([l for _, l in prev[-3:]])) if prev else np.nan
            n_prev[idx] = len(prev)
    d["lag1_log"], d["mean3_log"], d["n_prev"] = pd.Series(lag1), pd.Series(mean3), pd.Series(n_prev)
    district = load_district() if district is None else district
    groups = {k: g for k, g in district.groupby(["state", "crop", "season"])}
    bu = []
    for r in d.itertuples():
        g = groups.get((r.state, r.crop, r.season))
        e = None if g is None else bottom_up_from_group(g, int(r.year), int(r.year) - 1)
        bu.append(np.log(e[0]) if e else np.nan)
    d["district_log"] = bu
    crop_mean = np.log(d.loc[d["split"] == "train", "yield_t_ha"]).groupby(d["crop"]).mean()
    for c in ["lag1_log", "mean3_log", "district_log"]:
        d[c + "_missing"] = d[c].isna().astype(float)
        d[c] = d[c].fillna(d["mean3_log"]).fillna(d["crop"].map(crop_mean))
    return d.loc[df.index]


# ----------------------------------------------------------------------------- IMD rainfall
def load_imd_state(path=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (state x year rainfall windows, state normals 1961-2010). `path`: another copy of the IMD
    sub-divisional file (e.g. the 1901-2017 release used for the untouched 2015-2017 test)."""
    st = C.states_config()
    r = pd.read_csv(path or C.IMD_SUBDIV)
    r["SUBDIVISION"] = r["SUBDIVISION"].astype(str).str.upper()
    r = r.set_index(["SUBDIVISION", "YEAR"])[MONTHS + ["ANNUAL"]]
    nxt = r.copy()
    nxt.index = pd.MultiIndex.from_arrays([nxt.index.get_level_values(0), nxt.index.get_level_values(1) - 1])

    out = pd.DataFrame(index=r.index)
    out["KH"] = r[["JUN", "JUL", "AUG", "SEP"]].sum(axis=1, min_count=4)
    out["SM"] = r[["MAR", "APR", "MAY"]].sum(axis=1, min_count=3)
    out["AN"] = r["ANNUAL"]
    rb_this = r[["OCT", "NOV", "DEC"]].sum(axis=1, min_count=3)
    rb_next = nxt.reindex(r.index)[["JAN", "FEB", "MAR"]].sum(axis=1, min_count=3)
    out["RB"] = rb_this + rb_next
    out = out.reset_index()

    rows = []
    for state, subs in st["imd_subdivisions"].items():
        sub = out[out["SUBDIVISION"].isin(subs)]
        if sub.empty:
            continue
        agg = sub.groupby("YEAR")[["KH", "RB", "SM", "AN"]].mean().reset_index()
        # v2: 1 if a sub-division's annual total is missing (a missing month), so the state annual mean covers
        # fewer sub-divisions than the season totals (e.g. Karnataka 2012: Coastal Karnataka lacks January)
        agg["AN_partial"] = sub.groupby("YEAR")["AN"].apply(lambda x: float(x.isna().any())).to_numpy()
        agg["state"] = state
        rows.append(agg)
    state_year = pd.concat(rows, ignore_index=True).rename(columns={"YEAR": "year"})

    y0, y1 = st["rainfall_normal_years"]
    normals = (state_year[(state_year["year"] >= y0) & (state_year["year"] <= y1)]
               .groupby("state")[["KH", "RB", "SM", "AN"]].agg(["mean", "std"]))
    normals.columns = [f"{w}_{s}" for w, s in normals.columns]
    return state_year, normals.reset_index()


# ----------------------------------------------------------------------------- NASA / soil / pesticides
def load_nasa() -> pd.DataFrame:
    return pd.read_csv(C.NASA_POWER)


def load_soil_state() -> pd.DataFrame:
    s = pd.read_csv(C.SOILGRIDS).dropna(subset=["phh2o"])
    agg = s.groupby("state").agg(
        soil_ph=("phh2o", "mean"), soil_soc_g_kg=("soc", "mean"), soil_n_g_kg=("nitrogen", "mean"),
        soil_clay_pct=("clay", "mean"), soil_sand_pct=("sand", "mean"), soil_cec=("cec", "mean"),
        soil_points=("phh2o", "size"),
    ).reset_index()
    agg["soil_oc_pct"] = agg["soil_soc_g_kg"] / 10.0   # g/kg -> %
    return agg


def load_pesticides_india() -> pd.DataFrame:
    p = pd.read_csv(C.BASE_PESTICIDES)
    p = p[p["Area"] == "India"][["Year", "Value"]].rename(columns={"Year": "year", "Value": "pesticides_national_t"})
    return p


# ----------------------------------------------------------------------------- build
def season_window(crop: str, season: str) -> str:
    st = C.states_config()
    return st.get("season_window_overrides", {}).get(crop, {}).get(season, st["season_window"].get(season, "AN"))


def _nasa_aligned(row: pd.Series, w: str) -> dict:
    srad_mix = np.nanmean([row["KH_SRAD"], row["RB_SRAD"]])
    if w == "KH":
        return dict(t2m=row.KH_T2M, tmax=row.KH_TMAX, rh=row.KH_RH, srad=row.KH_SRAD, gwr=row.KH_GWR, nasa_prec_season=row.KH_PREC)
    if w == "RB":
        return dict(t2m=row.RB_T2M, tmax=row.RB_TMAX_FM, rh=row.RB_RH, srad=row.RB_SRAD, gwr=row.RB_GWR, nasa_prec_season=row.RB_PREC)
    if w == "SM":
        return dict(t2m=row.SM_T2M, tmax=row.SM_TMAX, rh=row.AN_RH, srad=srad_mix, gwr=row.AN_GWR, nasa_prec_season=row.SM_PREC)
    return dict(t2m=row.AN_T2M, tmax=max(row.KH_TMAX, row.SM_TMAX), rh=row.AN_RH, srad=srad_mix, gwr=row.AN_GWR, nasa_prec_season=row.AN_PREC)


def split_of(year: int) -> str:
    sp = C.states_config()["split"]
    if sp["train"][0] <= year <= sp["train"][1]:
        return "train"
    if sp["validation"][0] <= year <= sp["validation"][1]:
        return "validation"
    if sp["test"][0] <= year <= sp["test"][1]:
        return "test"
    return "unused"


def build(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    apy, implausible = load_apy_state()
    imd, normals = load_imd_state()
    nasa = load_nasa()
    soil = load_soil_state()
    pest = load_pesticides_india()
    log = {"apy_state_records": len(apy) + len(implausible), "implausible_removed": len(implausible)}

    df = apy.copy()
    df["window"] = [season_window(c, s) for c, s in zip(df["crop"], df["season"])]

    # IMD rainfall aligned to the season window
    imd_long = imd.melt(id_vars=["state", "year"], value_vars=["KH", "RB", "SM", "AN"], var_name="window", value_name="rain_season_mm")
    df = df.merge(imd_long, on=["state", "year", "window"], how="left")
    df = df.merge(imd[["state", "year", "AN", "AN_partial"]].rename(columns={"AN": "rain_annual_mm", "AN_partial": "rain_annual_partial"}),
                  on=["state", "year"], how="left")
    norm_long = []
    for w in ["KH", "RB", "SM", "AN"]:
        t = normals[["state", f"{w}_mean", f"{w}_std"]].rename(columns={f"{w}_mean": "rain_normal_mm", f"{w}_std": "rain_normal_sd"})
        t["window"] = w
        norm_long.append(t)
    df = df.merge(pd.concat(norm_long), on=["state", "window"], how="left")
    df["rain_dep_pct"] = 100.0 * (df["rain_season_mm"] / df["rain_normal_mm"] - 1.0)

    # NASA POWER aligned to the season window
    df = df.merge(nasa, on=["state", "year"], how="left")
    aligned = pd.DataFrame([_nasa_aligned(r, w) if pd.notna(r.get("KH_T2M")) else {} for (_, r), w in zip(df.iterrows(), df["window"])],
                           index=df.index)
    df = pd.concat([df, aligned], axis=1)
    df["tmin_winter"] = df["RB_TMIN_DJF"]
    df["t2m_annual"] = df["AN_T2M"]          # annual mean temperature = the base paper's input
    df = df.drop(columns=[c for c in nasa.columns if c not in ("state", "year")])

    df = df.merge(soil, on="state", how="left")
    df = df.merge(pest, on="year", how="left")
    df["split"] = df["year"].map(split_of)

    log.update({
        "final_records": len(df),
        "missing_rain": int(df["rain_season_mm"].isna().sum()),
        "missing_nasa": int(df["t2m"].isna().sum()),
        "missing_soil": int(df["soil_ph"].isna().sum()),
        "by_split": df["split"].value_counts().to_dict(),
        "states": int(df["state"].nunique()),
    })
    cols = ["state", "crop", "season", "window", "year", "split", "yield_t_ha", "area_ha", "production_t", "n_districts",
            "rain_season_mm", "rain_annual_mm", "rain_annual_partial", "rain_normal_mm", "rain_normal_sd", "rain_dep_pct",
            "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr", "nasa_prec_season", "t2m_annual",
            "soil_ph", "soil_oc_pct", "soil_n_g_kg", "soil_clay_pct", "soil_sand_pct", "soil_cec", "soil_points",
            "pesticides_national_t"]
    df = df[cols].sort_values(["crop", "state", "season", "year"]).reset_index(drop=True)
    df = add_history_features(df)
    from pramana.models.forecasters import add_history_stats   # v2: trend_log, sd_log (earlier years only)
    df = add_history_stats(df)

    # district-level quality of each official state record (carried-forward / uniform / impossible district
    # figures, missing districts, composition shifts). Used to report results on trustworthy labels;
    # never used as a model input.
    from pramana.data.district import attach_quality
    q = attach_quality(df[["state", "crop", "season", "year", "yield_t_ha"]])
    df = df.merge(q[["state", "crop", "season", "year", "record_category", "record_issue", "record_trusted"]],
                  on=["state", "crop", "season", "year"], how="left")
    log["record_category"] = df["record_category"].value_counts().to_dict()
    if save:
        df.to_csv(C.INTEGRATED, index=False)
        implausible.to_csv(C.REAL_ANOMALIES, index=False)
    return df, implausible, log
