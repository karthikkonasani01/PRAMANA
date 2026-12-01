"""Phase 3 - investigate the base-paper MAE discrepancy and the twin-leakage finding.

Writes reports/tables/p3_base_paper_mae_hypotheses.csv, p3_base_paper_seed_mae.csv,
p3_base_paper_twins.json. Nothing here changes stage-1 outputs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.data.base_dataset import CATEGORICAL, NUMERIC, TARGET, load_base_india  # noqa: E402
from pramana.models.baseline_paper import make_models, split_paper  # noqa: E402

T = C.REPORTS / "tables"
HG = 1e-4  # hg/ha -> t/ha

# Values printed in the paper (Section IV, text accompanying Tables 3 and 5), t/ha
PAPER = {("default", "YGBR"): (0.0827, 0.0873), ("default", "YK-NN"): (0.0719, 0.0921),
         ("default", "YMLR (linear)"): (0.3202, 0.3310),
         ("tuned", "YGBR"): (0.0160, 0.0182), ("tuned", "YK-NN"): (0.0380, 0.0769)}


def run(df, setting, seed=42):
    tr, te = split_paper(df, seed)
    out = {}
    for name, m in make_models(setting).items():
        m.fit(tr[NUMERIC + CATEGORICAL], tr[TARGET])
        out[name] = (m.predict(tr[NUMERIC + CATEGORICAL]), m.predict(te[NUMERIC + CATEGORICAL]), tr, te)
    return out


def main():
    df, _ = load_base_india()
    y_all_t = df[TARGET] * HG
    rows = []
    for setting in ("default", "tuned"):
        res = run(df, setting)
        for name, (p_tr, p_te, tr, te) in res.items():
            if (setting, name) not in PAPER:
                continue
            y_te = te[TARGET].to_numpy() * HG
            pt = p_te * HG
            ytr = tr[TARGET].to_numpy() * HG
            mae = mean_absolute_error(y_te, pt)
            paper_te = PAPER[(setting, name)][1]
            rows.append({
                "setting": setting, "model": name, "paper_test_MAE_t_ha": paper_te,
                "ours_MAE_t_ha": mae,
                "ratio_ours_over_paper": mae / paper_te,
                # hypotheses: MAE reported on a rescaled target
                "H1_MAE_on_standardised_target": mae / ytr.std(),
                "H2_MAE_on_minmax_scaled_target": mae / (ytr.max() - ytr.min()),
                "H3_MAE_in_log_units": float(np.mean(np.abs(np.log(pt) - np.log(y_te)))),
                "H4_MAE_hg_ha_divided_by_1e5": mae / 10,
                "R2_test_pct": 100 * r2_score(y_te, pt),
            })
    hyp = pd.DataFrame(rows)

    # H5: the six crops named in the paper's text (file has 8: + Maize, Cassava)
    six = df[df["Item"].isin(["Potatoes", "Rice, paddy", "Sorghum", "Soybeans", "Sweet potatoes", "Wheat"])]
    for setting in ("default", "tuned"):
        res = run(six, setting)
        for name, (_, p_te, _, te) in res.items():
            m = hyp["setting"].eq(setting) & hyp["model"].eq(name)
            if m.any():
                hyp.loc[m, "H5_MAE_six_crops_only"] = mean_absolute_error(te[TARGET] * HG, p_te * HG)
    hyp.to_csv(T / "p3_base_paper_mae_hypotheses.csv", index=False)

    # H6: split randomness - tuned YGBR test MAE over 30 seeds
    seeds = []
    for s in range(30):
        tr, te = split_paper(df, s)
        m = make_models("tuned")["YGBR"].fit(tr[NUMERIC + CATEGORICAL], tr[TARGET])
        seeds.append({"seed": s, "test_MAE_t_ha": mean_absolute_error(te[TARGET] * HG, m.predict(te[NUMERIC + CATEGORICAL]) * HG)})
    for s in range(30):
        tr, te = split_paper(six, s)
        m = make_models("tuned")["YGBR"].fit(tr[NUMERIC + CATEGORICAL], tr[TARGET])
        seeds.append({"seed": s, "crops": "six named in paper",
                      "test_MAE_t_ha": mean_absolute_error(te[TARGET] * HG, m.predict(te[NUMERIC + CATEGORICAL]) * HG)})
    sd = pd.DataFrame(seeds)
    sd["crops"] = sd["crops"].fillna("all eight in file")
    sd.to_csv(T / "p3_base_paper_seed_mae.csv", index=False)

    # twins: (a) same crop + year + yield ("target/group twin"), (b) identical full feature row, (c) both
    tr, te = split_paper(df, 42)
    feat = NUMERIC + CATEGORICAL
    key_a = set(zip(tr["Item"], tr["Year"], tr[TARGET]))
    key_b = set(map(tuple, tr[feat].astype(str).to_numpy()))
    key_c = set(map(tuple, tr[feat + [TARGET]].astype(str).to_numpy()))
    twins = {
        "test_rows": int(len(te)),
        "share_test_rows_with_train_row_same_crop_year_and_yield_pct": 100 * float(np.mean([k in key_a for k in zip(te["Item"], te["Year"], te[TARGET])])),
        "share_test_rows_with_identical_feature_row_in_train_pct": 100 * float(np.mean([tuple(r) in key_b for r in te[feat].astype(str).to_numpy()])),
        "share_test_rows_with_identical_features_and_yield_in_train_pct": 100 * float(np.mean([tuple(r) in key_c for r in te[feat + [TARGET]].astype(str).to_numpy()])),
        "rows_per_crop_year_median": float(df.groupby(["Item", "Year"]).size().median()),
        "what_differs_between_rows_of_one_crop_year": {c: int(df.groupby(["Item", "Year"])[c].nunique().max()) for c in NUMERIC + [TARGET]},
        "tuned_YGBR_test_MAE_over_30_seeds": {c: {"min": g.test_MAE_t_ha.min(), "median": g.test_MAE_t_ha.median(), "max": g.test_MAE_t_ha.max()} for c, g in sd.groupby("crops")},
        "yield_std_t_ha_train": float(y_all_t.std()),
    }
    (T / "p3_base_paper_twins.json").write_text(json.dumps(twins, indent=1))
    pd.set_option("display.width", 250)
    print(hyp.round(4).to_string(index=False))
    print(json.dumps(twins, indent=1))


if __name__ == "__main__":
    main()
