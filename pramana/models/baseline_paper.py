"""Stage 1 - reproduction of the base paper's models and evaluation protocol.

Models (paper Section III-F):
  YGBR  GradientBoostingRegressor  default: lr=0.1, n_estimators=100   tuned: lr=0.5, n_estimators=150
  YK-NN KNeighborsRegressor        default: k=5                        tuned: k=3
  YMLR  "multivariate logistic regression" - logistic regression cannot fit a
        continuous yield, so the reproducible equivalent is multivariate *linear*
        regression (LinearRegression). This is stated in the report.

Evaluation protocols
  paper      random 80/20 split (what the paper did)
  group      GroupKFold on (crop, year): all copies of one crop-year stay on one side
  temporal   train 1990-2008, test 2009-2013 (a real forecasting setting)

Why the extra protocols: in the public file every crop-year yield appears ~18 times
(one row per temperature station), so a random split puts copies of the same yield
in train and test. `twin_rate()` measures that directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pramana.data.base_dataset import CATEGORICAL, HG_PER_HA_TO_T_PER_HA, NUMERIC, TARGET

SEED = 42


# ----------------------------------------------------------------------------- pipeline
def preprocessor() -> ColumnTransformer:
    """StandardScaler on numeric columns + one-hot on crop (eqs. 3-6).

    Full one-hot (8 dummies + 3 numeric = 11 inputs). The paper states n = 10, which
    would mean drop='first'; but with drop='first' the *default* GBR cannot isolate the
    reference crop (Cassava) and scores R2 ~85%, far from the paper's 99.13%. Full
    one-hot reproduces the paper's reported scores (tuned YGBR 99.99% vs 99.98%), so it
    is the closer reproduction. See reports/STAGE1_REPRODUCTION.md.
    """
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def make_models(setting: str = "default") -> dict[str, Pipeline]:
    if setting == "default":
        gbr = GradientBoostingRegressor(random_state=SEED)
        knn = KNeighborsRegressor(n_neighbors=5)
    elif setting == "tuned":  # values reported in the paper (Table 4 / Section IV-B)
        gbr = GradientBoostingRegressor(learning_rate=0.5, n_estimators=150, random_state=SEED)
        knn = KNeighborsRegressor(n_neighbors=3)
    else:
        raise ValueError(setting)
    return {
        "YMLR (linear)": Pipeline([("prep", preprocessor()), ("model", LinearRegression())]),
        "YK-NN": Pipeline([("prep", preprocessor()), ("model", knn)]),
        "YGBR": Pipeline([("prep", preprocessor()), ("model", gbr)]),
    }


class CropMeanBaseline:
    """Naive reference: predict the training mean yield of the crop. No weather at all."""

    def fit(self, X: pd.DataFrame, y):
        self.means_ = pd.Series(np.asarray(y), index=X.index).groupby(X["Item"]).mean()
        self.global_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame):
        return X["Item"].map(self.means_).fillna(self.global_).to_numpy()


# ----------------------------------------------------------------------------- metrics
def regression_metrics(y_true_hg, y_pred_hg, crops=None) -> dict:
    """Metrics in the paper's units: MAE/RMSE in t/ha, R2 in %. Adds MAPE and within-crop R2."""
    yt = np.asarray(y_true_hg, float) * HG_PER_HA_TO_T_PER_HA
    yp = np.asarray(y_pred_hg, float) * HG_PER_HA_TO_T_PER_HA
    ape = np.abs(yp - yt) / np.abs(yt)
    out = {
        "MAE_t_ha": mean_absolute_error(yt, yp),
        "RMSE_t_ha": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2_pct": 100 * r2_score(yt, yp),
        "MAPE_pct": 100 * float(np.mean(ape)),
        "P95_APE_pct": 100 * float(np.quantile(ape, 0.95)),   # error of the worst 5% of predictions
        "max_APE_pct": 100 * float(np.max(ape)),              # worst single prediction
    }
    if crops is not None:
        crops = np.asarray(crops)
        per = []
        for c in np.unique(crops):
            m = crops == c
            if m.sum() >= 3 and np.var(yt[m]) > 0:
                per.append(r2_score(yt[m], yp[m]))
        out["within_crop_R2_pct"] = 100 * float(np.mean(per)) if per else np.nan
    return out


def twin_rate(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Share of test rows whose exact (crop, year, yield) also appears in the training set."""
    keys = set(zip(train["Item"], train["Year"], train[TARGET]))
    hits = [(i, y, t) in keys for i, y, t in zip(test["Item"], test["Year"], test[TARGET])]
    return float(np.mean(hits))


# ----------------------------------------------------------------------------- protocols
def split_paper(df: pd.DataFrame, seed: int = SEED):
    return train_test_split(df, test_size=0.2, random_state=seed)


def split_temporal(df: pd.DataFrame, test_from: int = 2009):
    return df[df["Year"] < test_from], df[df["Year"] >= test_from]


def crop_year_groups(df: pd.DataFrame) -> np.ndarray:
    return (df["Item"] + "_" + df["Year"].astype(str)).to_numpy()


def fit_eval(models: dict, train: pd.DataFrame, test: pd.DataFrame, include_naive: bool = True) -> pd.DataFrame:
    X_tr, y_tr = train[NUMERIC + CATEGORICAL], train[TARGET]
    X_te, y_te = test[NUMERIC + CATEGORICAL], test[TARGET]
    rows = []
    all_models = dict(models)
    if include_naive:
        all_models = {"Crop-mean (no weather)": CropMeanBaseline(), **all_models}
    for name, m in all_models.items():
        m.fit(X_tr, y_tr)
        tr = regression_metrics(y_tr, m.predict(X_tr), train["Item"])
        te = regression_metrics(y_te, m.predict(X_te), test["Item"])
        rows.append({"model": name, **{f"train_{k}": v for k, v in tr.items()}, **{f"test_{k}": v for k, v in te.items()}})
    return pd.DataFrame(rows)


def group_cv_eval(models: dict, df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Out-of-fold metrics with GroupKFold on (crop, year)."""
    groups = crop_year_groups(df)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    rows = []
    all_models = {"Crop-mean (no weather)": CropMeanBaseline(), **models}
    for name, m in all_models.items():
        pred = np.zeros(len(df))
        for tr_idx, te_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            pred[te_idx] = m.predict(X.iloc[te_idx])
        rows.append({"model": name, **{f"test_{k}": v for k, v in regression_metrics(y, pred, df["Item"]).items()}})
    return pd.DataFrame(rows)


def group_cv_per_crop(model, df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Per-crop error of one model under crop-year GroupKFold (shows single-prediction failures)."""
    groups = crop_year_groups(df)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    pred = np.zeros(len(df))
    for tr_idx, te_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred[te_idx] = model.predict(X.iloc[te_idx])
    d = df.assign(pred=pred, ape=np.abs(pred - y) / y)
    rows = []
    for crop, g in d.groupby("Item"):
        rows.append({
            "crop": crop, "rows": len(g),
            "mean_yield_t_ha": g[TARGET].mean() / 1e4,
            "MAPE_pct": 100 * g.ape.mean(),
            "worst_APE_pct": 100 * g.ape.max(),
            "max_pred_over_max_actual": (g.pred.max() / g[TARGET].max()),
        })
    return pd.DataFrame(rows)


def kfold_table(df: pd.DataFrame, ks=range(2, 12)) -> pd.DataFrame:
    """Replicates the paper's Table 4: mean RMSE (hg/ha) and R2 over K shuffled folds."""
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET].to_numpy()
    models = {
        "KNeighborsRegressor(k=3)": Pipeline([("prep", preprocessor()), ("model", KNeighborsRegressor(n_neighbors=3))]),
        "GradientBoostingRegressor(lr=0.5,n=150)": Pipeline(
            [("prep", preprocessor()), ("model", GradientBoostingRegressor(learning_rate=0.5, n_estimators=150, random_state=SEED))]
        ),
    }
    rows = []
    for k in ks:
        row = {"folds": k}
        for name, m in models.items():
            rmses, r2s = [], []
            for tr, te in KFold(n_splits=k, shuffle=True, random_state=SEED).split(X):
                m.fit(X.iloc[tr], y[tr])
                p = m.predict(X.iloc[te])
                rmses.append(np.sqrt(mean_squared_error(y[te], p)))
                r2s.append(r2_score(y[te], p))
            row[f"{name} RMSE(hg/ha)"] = float(np.mean(rmses))
            row[f"{name} R2"] = float(np.mean(r2s))
        rows.append(row)
    t = pd.DataFrame(rows)
    mean = t.drop(columns="folds").mean().to_dict()
    std = t.drop(columns="folds").std().to_dict()
    t = pd.concat([t, pd.DataFrame([{"folds": "Mean", **mean}, {"folds": "Std. deviation", **std}])], ignore_index=True)
    return t


def grid_search(df: pd.DataFrame, cv_kind: str = "kfold") -> pd.DataFrame:
    """GridSearchCV for GBR and KNN with shuffled KFold (paper) or GroupKFold (leakage-free)."""
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    if cv_kind == "kfold":
        cv, groups = KFold(5, shuffle=True, random_state=SEED), None
    else:
        cv, groups = GroupKFold(5), crop_year_groups(df)
    grids = {
        "YGBR": (
            Pipeline([("prep", preprocessor()), ("model", GradientBoostingRegressor(random_state=SEED))]),
            {"model__learning_rate": [0.05, 0.1, 0.5], "model__n_estimators": [100, 150, 300], "model__max_depth": [2, 3, 4]},
        ),
        "YK-NN": (
            Pipeline([("prep", preprocessor()), ("model", KNeighborsRegressor())]),
            {"model__n_neighbors": [1, 2, 3, 5, 7, 10, 15, 25]},
        ),
    }
    rows = []
    for name, (pipe, grid) in grids.items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="r2", n_jobs=-1)
        gs.fit(X, y, groups=groups)
        rows.append({"model": name, "cv": cv_kind, "best_params": str(gs.best_params_), "best_cv_R2_pct": 100 * gs.best_score_})
    return pd.DataFrame(rows)
