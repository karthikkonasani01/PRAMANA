"""Stage 3 - train the Baseline and Enhanced yield models (and the PRAMANA agents around them).

Baseline = the base paper's inputs (crop, annual rainfall, annual temperature, pesticides)
Enhanced = + state, season, trend, season-aligned weather, stress extremes, soil

Run:  python scripts/03_train_models.py
Out:  models/pramana_enhanced.joblib, models/pramana_baseline.joblib
      reports/tables/stage3_prediction_metrics.csv, reports/figures/stage3_feature_importance.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pramana import config as C  # noqa: E402
from pramana.evaluation import plotstyle as ps  # noqa: E402
from pramana.evaluation.metrics import prediction_metrics  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402

BASELINE_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3}   # chosen on validation MAPE


def main():
    df = pd.read_csv(C.INTEGRATED)
    models = {
        "Baseline (base-paper inputs)": Pramana("baseline", model_params=BASELINE_PARAMS).fit(df),
        "Weather + soil (no recent yields)": Pramana("weather_soil").fit(df),
        "Enhanced (PRAMANA inputs)": Pramana("enhanced").fit(df),
    }
    models["Baseline (base-paper inputs)"].save(C.MODELS_DIR / "pramana_baseline.joblib")
    models["Enhanced (PRAMANA inputs)"].save(C.MODELS_DIR / "pramana_enhanced.joblib")

    rows = []
    for name, pr in models.items():
        for split in ["validation", "test"]:
            part = df[df["split"] == split]
            cand = pr.candidates(part)
            m = prediction_metrics(part["yield_t_ha"], cand["y_pred"])
            cov = float(np.mean((part["yield_t_ha"] >= cand["y_lo"]) & (part["yield_t_ha"] <= cand["y_hi"])))
            rows.append({"model": name, "split": split, **m, "interval80_coverage_pct": 100 * cov,
                         "median_interval_width_pct": 100 * float(cand["rel_width"].median())})
    res = pd.DataFrame(rows)
    res.to_csv(C.TABLES / "stage3_prediction_metrics.csv", index=False)
    print(res.round(3).to_string(index=False))

    # feature importance of the enhanced point model (grouped back to original inputs)
    ps.apply()
    import matplotlib.pyplot as plt
    pr = models["Enhanced (PRAMANA inputs)"]
    # permutation importance on the validation years: how much worse the model gets when one input is shuffled
    from sklearn.inspection import permutation_importance
    val = df[df["split"] == "validation"]
    cols = pr.model.columns_
    pi = permutation_importance(pr.model.point_, val[cols], np.log(val["yield_t_ha"]), n_repeats=5, random_state=0,
                                scoring="neg_mean_squared_error")
    names = {"lag1_log": "last year's yield", "mean3_log": "3-year average yield", "district_log": "district expectation",
             "n_prev": "years of history", "lag1_log_missing": "no recent yield (flag)", "mean3_log_missing": "no history (flag)",
             "district_log_missing": "no district history (flag)"}
    grouped = {names.get(c, c): max(v, 0.0) for c, v in zip(cols, pi.importances_mean)}
    tot = sum(grouped.values()) or 1.0
    grouped = {k: v / tot for k, v in grouped.items()}
    g = pd.Series(grouped).sort_values(ascending=False).head(12)
    g.rename("importance_share").to_csv(C.TABLES / "stage3_feature_importance.csv", index_label="feature")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [ps.BLUE] * len(g)
    ps.hbar(ax, list(g.index), list(100 * g.values), colors, fmt="{:.1f}%", xlabel="Share of total importance (permutation, validation years)",
            title="Enhanced yield model - what drives the prediction")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "stage3_feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
