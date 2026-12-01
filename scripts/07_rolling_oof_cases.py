"""Phase 4a - rolling-origin out-of-fold (OOF) verification cases for target years 2004-2011.

For each target year Y: train the v2 predictor on years <= Y-3, calibrate its interval on Y-2..Y-1,
fit the agents on years <= Y-1 (history) / <= Y-3 (climatology), and run all agents on the
records of year Y with candidate = the model's prediction. Labels come from the reported yield:
reliable APE <= 15%, borderline 15-30%, unreliable > 30%.

These cases are the ONLY data used to fit v2 verifier weights (V5, V6) and decision thresholds.
Output: reports/tables/p4_oof_cases.csv.gz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.evaluation.temporal import TUNING_YEARS, check_fold, relabel, three_way_fold  # noqa: E402
from pramana.models.forecasters import refill_history  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402


def label(ape: float) -> str:
    return "reliable" if ape <= 0.15 else ("unreliable" if ape > 0.30 else "borderline")


def main():
    d = pd.read_csv(C.INTEGRATED)
    parts = []
    for Y in TUNING_YEARS:
        t0 = time.perf_counter()
        fold = three_way_fold(Y)
        dd = relabel(d, fold)
        check_fold(dd, fold)
        dd = refill_history(dd, dd.split == "train")
        pr = Pramana("residual").fit(dd)
        te = dd[dd.split == "test"]
        tab = pr.agent_table(te)
        meta = te[["state", "crop", "season", "year", "yield_t_ha", "record_category"]]
        out = pd.concat([meta, tab], axis=1)
        out["ape"] = (out["y_pred"] - out["yield_t_ha"]).abs() / out["yield_t_ha"]
        out["label"] = out["ape"].map(label)
        out["fold_train_end"], out["fold_cal_years"] = fold.train_end, "-".join(map(str, fold.cal_years))
        parts.append(out)
        print(f"Y={Y}: {len(te)} cases, {out.label.value_counts().to_dict()}, {time.perf_counter() - t0:.1f}s", flush=True)
    oof = pd.concat(parts)
    oof.to_csv(C.REPORTS / "tables" / "p4_oof_cases.csv.gz", index=False)
    print(oof.label.value_counts().to_dict(), "cases:", len(oof))


if __name__ == "__main__":
    main()
