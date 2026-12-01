"""Phase 6a - build and FREEZE the independent validation benchmark (before any v2 verifier is tuned).

Every case is a real record from the benchmark years 2012-2014 plus a candidate yield to be verified.
No case is constructed from PRAMANA's own agent thresholds (yield ceilings, heat limits, pH limits,
season tables, z-score ramps). Label rules use only reported yields, external conventions (units,
IMD rainfall categories) or external data (FAOSTAT national yields).

Categories
  A  real_prediction      v2 predictor (M6) output; label from its error vs the reported yield
                          (reliable <= 15%, borderline 15-30%, unreliable > 30%)
  C  entry_error          reported yield x a unit/data-entry factor: quintal/ha as t/ha (x10), decimal
                          shift (x0.1), per-acre/per-ha confusion (x2.471, x0.4047), first two digits
                          transposed, another crop's yield (same state, season, year). Kept only if the
                          value moves > 30%. Label: data_error
  D  drought_extreme      records in IMD 'deficient' or worse seasons (rainfall departure <= -20%) or with
                          season Tmax >= 2 SD above the 1997-2009 state-window mean.
                          D-pred: M6 prediction, error label.  D-rep: reported yield, label genuine
  E  reporting_anomaly    reported yields whose district records show structural reporting problems
                          (carried-forward, one factor for all districts, impossible district figures).
                          Label: suspected (the same district checks feed the Historical agent: partly circular)
  G  geographic_ood       leave-one-state-out M6 prediction. G1: state's own yield history available as
                          input; G2: no local history (history inputs replaced by the training crop mean).
                          Error label
  H  noisy_inputs         M6 prediction from inputs with data-derived noise: season rainfall x lognormal
                          (sd of within-state log(IMD/NASA) disagreement), soil pH + normal (half the
                          median within-state point range). Error label
  I  valid_unusual        reported yields >= 30% away from the record's 3-year mean, no district reporting
                          problem. Label genuine (should not be flagged)
  R  genuine_reported     every reported test-year yield. Label genuine (reference false-flag rate)
  J  external_implausible 1.25 x the highest national average yield ever reported by any country to
                          FAOSTAT (1961-2016) for the crop. Label data_error
  F  missing_evidence     defined in the evaluation (same records as A with one or more evidence sources
                          withdrawn); listed here with candidate = M6 prediction

Output: data/benchmark/independent_benchmark.csv (+ FROZEN.json with SHA-256 and creation info)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.models.forecasters import refill_history  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402

OUT = C.ROOT / "data" / "benchmark"
SEED = 2026
CAND = ["y_pred", "y_model", "y_lo", "y_hi", "rel_width", "ood", "y_cf_normal"]
FAO_ITEM = {"Rice": "Rice, paddy", "Wheat": "Wheat", "Maize": "Maize", "Potato": "Potatoes", "Sweet potato": "Sweet potatoes",
            "Sorghum": "Sorghum", "Soybean": "Soybeans", "Cassava": "Cassava"}


def label_error(pred, actual):
    ape = abs(pred - actual) / actual
    return "reliable" if ape <= 0.15 else ("unreliable" if ape > 0.30 else "borderline")


def case(cat, sub, r, cand_row, kind, label, rule, evidence="", overrides=None, factor=np.nan, y_pred=None):
    c = {k: float(cand_row[k]) for k in CAND}
    if y_pred is not None:
        c["y_pred"] = float(y_pred)
    return {"category": cat, "subcategory": sub, "state": r["state"], "crop": r["crop"], "season": r["season"],
            "year": int(r["year"]), "actual_yield_t_ha": float(r["yield_t_ha"]), "candidate_kind": kind, "factor": factor,
            "label": label, "label_rule": rule, "evidence": evidence, "overrides": json.dumps(overrides or {}),
            **{f"cand_{k}": v for k, v in c.items()}}


def no_history(df: pd.DataFrame, crop_mean: pd.Series) -> pd.DataFrame:
    d = df.copy()
    cm = d["crop"].map(crop_mean)
    for c in ("lag1_log", "mean3_log", "district_log", "trend_log"):
        d[c] = cm
    for c in ("lag1_log_missing", "mean3_log_missing", "district_log_missing"):
        d[c] = 1.0
    d["n_prev"], d["sd_log"] = 0, np.nan
    return d


def main():
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(C.INTEGRATED)
    pr = Pramana("residual").fit(d)
    te = d[d.split == "test"].copy()
    cand = pr.candidates(te)
    rows = []

    # A real predictions
    for i, r in te.iterrows():
        rows.append(case("A", "real_prediction", r, cand.loc[i], "model", label_error(cand.loc[i, "y_pred"], r["yield_t_ha"]),
                         "APE of M6 prediction vs reported yield"))
    # C entry errors (one per record, error type assigned round-robin in a seeded random order)
    types = ["quintal_as_tonne_x10", "decimal_shift_x0.1", "per_acre_area_x2.471", "per_acre_yield_x0.4047", "digit_transposition", "wrong_crop"]
    order = rng.permutation(len(te))
    by_key = d.set_index(["state", "season", "year", "crop"])["yield_t_ha"]
    for k, j in enumerate(order):
        r = te.iloc[j]
        i = te.index[j]
        t = types[k % len(types)]
        v = r["yield_t_ha"]
        new, ev = None, ""
        if t == "quintal_as_tonne_x10":
            new = v * 10
        elif t == "decimal_shift_x0.1":
            new = v * 0.1
        elif t == "per_acre_area_x2.471":
            new = v * 2.471
        elif t == "per_acre_yield_x0.4047":
            new = v * 0.4047
        elif t == "digit_transposition":
            s = f"{v:.2f}"
            digits = [ch for ch in s if ch.isdigit()]
            first = next((q for q, ch in enumerate(digits) if ch != "0"), None)
            if first is not None and first + 1 < len(digits) and digits[first] != digits[first + 1]:
                digits[first], digits[first + 1] = digits[first + 1], digits[first]
                new = float("".join(digits)) / 100
        else:
            others = [c for c in FAO_ITEM if c != r["crop"] and (r["state"], r["season"], r["year"], c) in by_key.index]
            if others:
                oc = others[rng.integers(len(others))]
                new, ev = float(by_key[(r["state"], r["season"], r["year"], oc)]), f"{oc} yield entered for {r['crop']}"
        if new is not None and abs(math.log(new / v)) > math.log(1.3):
            rows.append(case("C", t, r, cand.loc[i], "reported_transformed", "data_error", "unit / entry-error typology",
                             ev, factor=new / v, y_pred=new))
    # D drought / extreme heat (climatology from the training years)
    clim = d[d.split == "train"].groupby(["state", "window"])["tmax"].agg(["mean", "std"])
    z = np.array([(r.tmax - clim.loc[(r.state, r.window), "mean"]) / clim.loc[(r.state, r.window), "std"]
                  if (r.state, r.window) in clim.index and clim.loc[(r.state, r.window), "std"] > 0 else np.nan for r in te.itertuples()])
    te["tmax_z"] = z
    for i, r in te.iterrows():
        sub = []
        if r["rain_dep_pct"] <= -20:
            sub.append("imd_deficient_or_worse")
        if r["tmax_z"] >= 2:
            sub.append("tmax_ge_2sd")
        if not sub:
            continue
        ev = f"rain departure {r['rain_dep_pct']:.0f}%, tmax z {r['tmax_z']:.1f}"
        rows.append(case("D", "+".join(sub) + "|pred", r, cand.loc[i], "model", label_error(cand.loc[i, "y_pred"], r["yield_t_ha"]),
                         "APE of M6 prediction", ev))
        rows.append(case("D", "+".join(sub) + "|reported", r, cand.loc[i], "reported", "genuine", "official reported yield",
                         ev, y_pred=r["yield_t_ha"]))
    # E reporting anomalies (district structure)
    for i, r in te[te["record_category"] == "record problem"].iterrows():
        rows.append(case("E", "district_structure", r, cand.loc[i], "reported", "suspected",
                         "district-level structure (also used by the Historical agent)", str(r["record_issue"]), y_pred=r["yield_t_ha"]))
    # G leave-one-state-out (G1 with local history as input, G2 without)
    for state in sorted(te["state"].unique()):
        held = d["state"] == state
        dd = d.copy()
        dd.loc[held & dd.split.isin(["train", "validation"]), "split"] = "unused"
        dd.loc[~held & (dd.split == "test"), "split"] = "unused"
        dd = refill_history(dd, dd.split == "train")
        p = Pramana("residual").fit(dd)
        crop_mean = np.log(dd.loc[dd.split == "train", "yield_t_ha"]).groupby(dd.loc[dd.split == "train", "crop"]).mean()
        tes = dd[dd.split == "test"]
        for sub, frame in (("G1_local_history", tes), ("G2_no_local_history", no_history(tes, crop_mean))):
            cs = p.candidates(frame)
            for i, r in frame.iterrows():
                ov = {} if sub.startswith("G1") else {c: (None if pd.isna(r[c]) else float(r[c])) for c in
                                                       ("lag1_log", "mean3_log", "district_log", "trend_log", "n_prev",
                                                        "lag1_log_missing", "mean3_log_missing", "district_log_missing")}
                rows.append(case("G", sub, d.loc[i], cs.loc[i], "model_loso", label_error(cs.loc[i, "y_pred"], r["yield_t_ha"]),
                                 "APE of leave-one-state-out M6 prediction", f"held-out state {state}", ov))
    # H noisy inputs (data-derived scales)
    kh = d[d.window == "KH"]
    lr = np.log((kh["rain_season_mm"] + 20) / (kh["nasa_prec_season"] + 20))
    rain_sd = float((lr - lr.groupby(kh["state"]).transform("mean")).std())
    sp = pd.read_csv(C.REPORTS / "tables" / "p2_soil_point_spread.csv")
    ph_sd = float(sp.loc[sp.points > 1, "ph_range"].median() / 2)
    noisy = te.copy()
    noisy["rain_season_mm"] = noisy["rain_season_mm"] * np.exp(rng.normal(0, rain_sd, len(noisy)))
    noisy["rain_dep_pct"] = 100 * (noisy["rain_season_mm"] / noisy["rain_normal_mm"] - 1)
    noisy["soil_ph"] = noisy["soil_ph"] + rng.normal(0, ph_sd, len(noisy))
    cn = pr.candidates(noisy)
    for i, r in noisy.iterrows():
        rows.append(case("H", "rain_and_soil_noise", te.loc[i], cn.loc[i], "model", label_error(cn.loc[i, "y_pred"], r["yield_t_ha"]),
                         "APE of M6 prediction from noisy inputs", f"rain sd(log)={rain_sd:.3f}, pH sd={ph_sd:.3f}",
                         {"rain_season_mm": float(r["rain_season_mm"]), "rain_dep_pct": float(r["rain_dep_pct"]), "soil_ph": float(r["soil_ph"])}))
    # I valid unusual + R all genuine reported
    for i, r in te.iterrows():
        dev = math.log(r["yield_t_ha"]) - r["mean3_log"]
        if abs(dev) >= math.log(1.3) and r["record_category"] != "record problem":
            rows.append(case("I", "unusual_genuine", r, cand.loc[i], "reported", "genuine",
                             ">= 30% from 3-year mean, no district reporting problem", f"deviation {100 * (math.exp(dev) - 1):+.0f}%",
                             y_pred=r["yield_t_ha"]))
        rows.append(case("R", "all_reported", r, cand.loc[i], "reported", "genuine", "official reported yield", y_pred=r["yield_t_ha"]))
    # J external bound
    fao = pd.read_csv(C.DATA_RAW / "base_kaggle" / "yield.csv")
    bound = {c: float(fao.loc[fao.Item == it, "Value"].max()) / 1e4 for c, it in FAO_ITEM.items()}
    for j in rng.choice(len(te), 120, replace=False):
        r, i = te.iloc[j], te.index[j]
        rows.append(case("J", "above_world_max_national", r, cand.loc[i], "external_bound", "data_error",
                         "1.25 x max national yield ever reported to FAOSTAT", f"FAOSTAT max {bound[r['crop']]:.2f} t/ha",
                         factor=1.25 * bound[r["crop"]] / r["yield_t_ha"], y_pred=1.25 * bound[r["crop"]]))
    # F missing evidence (scenarios applied in the evaluation)
    for scen in ["no_weather", "no_soil", "no_history", "no_crop_requirement", "no_weather_no_soil", "history_only", "no_evidence"]:
        for i, r in te.iterrows():
            rows.append(case("F", scen, r, cand.loc[i], "model", label_error(cand.loc[i, "y_pred"], r["yield_t_ha"]),
                             "APE of M6 prediction; evidence withdrawn in evaluation"))

    b = pd.DataFrame(rows)
    b.insert(0, "case_id", [f"{c}{k:05d}" for k, c in enumerate(b["category"])])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "independent_benchmark.csv"
    b.to_csv(path, index=False, float_format="%.10g")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    info = {"file": "data/benchmark/independent_benchmark.csv", "sha256": sha,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "predictor": "M6 residual (v2), trained 1997-2009, conformal calibration 2010-11", "seed": SEED,
            "rain_noise_sd_log": rain_sd, "soil_ph_noise_sd": ph_sd, "faostat_bounds_t_ha": bound,
            "counts": b.groupby(["category", "label"]).size().reset_index().rename(columns={0: "n"}).to_dict("records"),
            "rule": "frozen before any v2 verifier (V5/V6) was fitted or calibrated; do not edit - rebuild only if this script changes"}
    (OUT / "FROZEN.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "counts"}, indent=1))
    print(b.groupby(["category", "subcategory", "label"]).size().to_string())


if __name__ == "__main__":
    main()
