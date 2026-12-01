"""Phase 4a - rolling-origin out-of-fold (OOF) verification cases for target years 2004-2011.

For each target year Y: train the v2 predictor on years <= Y-3, calibrate its interval on Y-2..Y-1,
fit the agents on years <= Y-1 (history) / <= Y-3 (climatology), and run all agents on the
records of year Y with candidate = the model's prediction. Labels come from the reported yield:
reliable APE <= 15%, borderline 15-30%, unreliable > 30%.

These cases are the ONLY data used to fit v2 verifier weights (V5, V6) and decision thresholds.
A second table holds unit / data-entry errors injected into the same OOF years with the typology of
pramana/evaluation/entry_errors.py (candidate = corrupted reported yield, label data_error). It is used
only to design and check the v2.1 claim gate (DEVELOPMENT_LOG Phase 6), never the 2012-14 benchmark.
Output: reports/tables/p4_oof_cases.csv.gz, p4_oof_entry_errors.csv.gz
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
from pramana.evaluation.entry_errors import TYPES, corrupt  # noqa: E402


def label(ape: float) -> str:
    return "reliable" if ape <= 0.15 else ("unreliable" if ape > 0.30 else "borderline")


def main():
    d = pd.read_csv(C.INTEGRATED)
    parts, errs = [], []
    rng = np.random.default_rng(404)
    by_key = d.set_index(["state", "season", "year", "crop"])["yield_t_ha"]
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
        cand = pr.candidates(te)
        keep, vals, kinds = [], [], []
        for k, (i, r) in enumerate(te.iloc[rng.permutation(len(te))].iterrows()):
            t = TYPES[k % len(TYPES)]
            new = corrupt(r, t, by_key, rng)
            if new is not None:
                keep.append(i); vals.append(new); kinds.append(t)
        ce = cand.loc[keep].copy()
        ce["y_pred"] = vals
        te_e = te.loc[keep]
        tab_e = pr.agent_table(te_e, cand=ce)
        oe = pd.concat([te_e[["state", "crop", "season", "year", "yield_t_ha"]], tab_e], axis=1)
        oe["error_type"], oe["label"] = kinds, "data_error"
        errs.append(oe)
        print(f"Y={Y}: {len(te)} cases, {out.label.value_counts().to_dict()}, {time.perf_counter() - t0:.1f}s", flush=True)
    oof = pd.concat(parts)
    oof.to_csv(C.REPORTS / "tables" / "p4_oof_cases.csv.gz", index=False)
    pd.concat(errs).to_csv(C.REPORTS / "tables" / "p4_oof_entry_errors.csv.gz", index=False)
    print(oof.label.value_counts().to_dict(), "cases:", len(oof))


if __name__ == "__main__":
    main()
