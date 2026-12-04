"""Final validation cycle - remaining base-paper MAE hypotheses (bounded; adds to scripts/01b, changes nothing).

Already tested (p3_base_paper_mae_hypotheses.csv): H1 standardised target, H2 min-max target, H3 log units,
H4 hg/ha / 1e5, H5 six crops, H6 30 split seeds. Added here:
  H7  the paper's MAE pairs compared on the TRAINING set too (the paper prints train and test MAE)
  H8  other test fractions (0.10, 0.25, 0.30)
  H9  exact-duplicate rows removed before splitting
  H10 inputs not standardised (raw numeric + one-hot); K-NN and linear regression are scale-sensitive
  H11 label-encoded crop instead of one-hot
A hypothesis explains the discrepancy only if it brings ours/paper close to 1 for every model at once.
Output: reports/tables/final/base_paper_mae_extra.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana import config as C  # noqa: E402
from pramana.data.base_dataset import CATEGORICAL, NUMERIC, TARGET, load_base_india  # noqa: E402
from pramana.models.baseline_paper import make_models  # noqa: E402

HG = 1e-4
PAPER = {("default", "YGBR"): (0.0827, 0.0873), ("default", "YK-NN"): (0.0719, 0.0921),
         ("default", "YMLR (linear)"): (0.3202, 0.3310),
         ("tuned", "YGBR"): (0.0160, 0.0182), ("tuned", "YK-NN"): (0.0380, 0.0769)}


def variant_models(setting, prep):
    ms = make_models(setting)
    for m in ms.values():
        m.steps[0] = ("prep", prep())
    return ms


def no_scaling():
    return ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


def label_enc():
    from sklearn.preprocessing import StandardScaler
    return ColumnTransformer([("num", StandardScaler(), NUMERIC), ("cat", OrdinalEncoder(), CATEGORICAL)])


def evaluate(df, setting, test_size=0.2, seed=42, prep=None):
    tr, te = train_test_split(df, test_size=test_size, random_state=seed)
    ms = make_models(setting) if prep is None else variant_models(setting, prep)
    out = {}
    for name, m in ms.items():
        if (setting, name) not in PAPER:
            continue
        m.fit(tr[NUMERIC + CATEGORICAL], tr[TARGET])
        out[name] = (mean_absolute_error(tr[TARGET] * HG, m.predict(tr[NUMERIC + CATEGORICAL]) * HG),
                     mean_absolute_error(te[TARGET] * HG, m.predict(te[NUMERIC + CATEGORICAL]) * HG))
    return out


def main():
    df, _ = load_base_india()
    rows = []
    variants = [("reproduction (paper protocol)", {}), ("H8 test fraction 0.10", {"test_size": 0.10}),
                ("H8 test fraction 0.25", {"test_size": 0.25}), ("H8 test fraction 0.30", {"test_size": 0.30}),
                ("H10 inputs not standardised", {"prep": no_scaling}), ("H11 crop label-encoded", {"prep": label_enc})]
    dedup = df.drop_duplicates()
    for setting in ("default", "tuned"):
        for vname, kw in variants:
            for name, (mtr, mte) in evaluate(df, setting, **kw).items():
                ptr, pte = PAPER[(setting, name)]
                rows.append({"hypothesis": vname, "setting": setting, "model": name, "ours_train_MAE": mtr, "paper_train_MAE": ptr,
                             "train_ratio": mtr / ptr, "ours_test_MAE": mte, "paper_test_MAE": pte, "test_ratio": mte / pte})
        for name, (mtr, mte) in evaluate(dedup, setting).items():
            ptr, pte = PAPER[(setting, name)]
            rows.append({"hypothesis": f"H9 exact duplicates removed ({len(df) - len(dedup)} rows)", "setting": setting,
                         "model": name, "ours_train_MAE": mtr, "paper_train_MAE": ptr, "train_ratio": mtr / ptr,
                         "ours_test_MAE": mte, "paper_test_MAE": pte, "test_ratio": mte / pte})
    r = pd.DataFrame(rows)
    out = C.REPORTS / "tables" / "final"
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "base_paper_mae_extra.csv", index=False)
    s = r.groupby("hypothesis")[["train_ratio", "test_ratio"]].agg(["min", "max"]).round(2)
    print(s.to_string())


if __name__ == "__main__":
    main()
