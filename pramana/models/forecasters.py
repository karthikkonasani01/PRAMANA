"""PRAMANA v2 forecasters: naive baselines (M0-M2) and the residual-learning model (M6).

M0  crop mean            exp(mean log yield of the crop in the training years)
M1  persistence          last earlier official yield of the same crop-state-season (lag1)
M2  3-year mean          mean log yield of the last three earlier records (mean3)
M6  residual learning    log y = log b + lambda * f(x),  b = a historical baseline (M1, M2 or a trend),
                         f learned on weather / soil anomalies; lambda in [0, 1] shrinks toward b.

All history inputs use earlier years only. `refill_history` recomputes the crop-mean fallback of the
history features from the fold's own training rows, so rolling-origin folds never borrow later years.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import theilslopes
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ANOM_COLS = ["t2m", "tmax", "tmin_winter", "rh", "srad", "gwr"]


# ----------------------------------------------------------------------------- history helpers
def refill_history(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Recompute the crop-mean fallback of lag1/mean3/district from `train_mask` rows only."""
    d = df.copy()
    crop_mean = np.log(d.loc[train_mask, "yield_t_ha"]).groupby(d.loc[train_mask, "crop"]).mean()
    no_hist = d["mean3_log_missing"] == 1
    cm = d["crop"].map(crop_mean)
    for c in ("lag1_log", "mean3_log", "district_log"):
        miss = d[c + "_missing"] == 1
        d.loc[miss & no_hist, c] = cm[miss & no_hist]
    return d


def add_history_stats(df: pd.DataFrame) -> pd.DataFrame:
    """trend_log: Theil-Sen extrapolation of the last <= 8 earlier log yields (>= 5 points, else mean3);
    sd_log: std of the last <= 5 earlier log yields (NaN -> crop median later). Earlier years only."""
    d = df.copy()
    trend, sd = pd.Series(np.nan, index=d.index), pd.Series(np.nan, index=d.index)
    for _, g in d.sort_values("year").groupby(["crop", "state", "season"]):
        ys, ls = g["year"].to_numpy(), np.log(g["yield_t_ha"].to_numpy())
        for i, idx in enumerate(g.index):
            m = (ys < ys[i]) & (ys >= ys[i] - 8)
            if m.sum() >= 5:
                slope, icpt, _, _ = theilslopes(ls[m], ys[m])
                slope = float(np.clip(slope, -0.05, 0.05))
                trend[idx] = np.median(ls[m][-3:]) + slope * (ys[i] - np.median(ys[m][-3:]))
            last5 = ls[(ys < ys[i])][-5:]
            if len(last5) >= 3:
                sd[idx] = float(np.std(last5, ddof=1))
    d["trend_log"] = trend.fillna(d["mean3_log"])
    d["sd_log"] = sd
    return d


# ----------------------------------------------------------------------------- naive forecasters
@dataclass
class NaiveForecaster:
    kind: str                      # "crop_mean" | "persistence" | "mean3" | "trend"

    def fit(self, train: pd.DataFrame) -> "NaiveForecaster":
        self.crop_mean_ = np.log(train["yield_t_ha"]).groupby(train["crop"]).mean()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "crop_mean":
            return np.exp(df["crop"].map(self.crop_mean_).to_numpy(dtype=float))
        col = {"persistence": "lag1_log", "mean3": "mean3_log", "trend": "trend_log"}[self.kind]
        return np.exp(df[col].to_numpy(dtype=float))


# ----------------------------------------------------------------------------- residual model (M6)
BASELINES = {"persistence": "lag1_log", "mean3": "mean3_log", "trend": "trend_log"}


def _learner(kind: str, params: dict, loss: str = "squared_error", alpha: float = 0.5):
    if kind == "ridge":
        return Ridge(alpha=params.get("alpha", 10.0))
    if kind == "hgb":
        kw = {"loss": "quantile", "quantile": alpha} if loss == "quantile" else {}
        return HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, max_iter=params.get("max_iter", 200),
                                             learning_rate=params.get("learning_rate", 0.03),
                                             max_leaf_nodes=params.get("max_leaf_nodes", 8),
                                             min_samples_leaf=params.get("min_samples_leaf", 30),
                                             l2_regularization=params.get("l2", 1.0), **kw)
    if kind == "gbr":
        kw = {"loss": "quantile", "alpha": alpha} if loss == "quantile" else {}
        return GradientBoostingRegressor(random_state=SEED, n_estimators=params.get("n_estimators", 200),
                                         learning_rate=params.get("learning_rate", 0.03), max_depth=params.get("max_depth", 2),
                                         subsample=0.8, min_samples_leaf=params.get("min_samples_leaf", 30), **kw)
    if kind == "rf":
        return RandomForestRegressor(random_state=SEED, n_estimators=params.get("n_estimators", 300),
                                     min_samples_leaf=params.get("min_samples_leaf", 30), max_features=0.5, n_jobs=1)
    raise ValueError(kind)


@dataclass
class ResidualModel:
    baseline: str = "mean3"
    learner: str = "hgb"
    params: dict = field(default_factory=dict)
    shrink: float = 1.0
    use_state: bool = False

    groups: tuple | None = None      # None = the v2.1 feature list (NUM); otherwise names from GROUPS

    NUM = ["rain_dep_pct", "log_rain_ratio", "rain_deficit", "rain_excess", "rainfed_x_dep",
           "t2m_anom", "tmax_anom", "tmin_winter_anom", "rh_anom", "srad_anom", "gwr_anom", "heat_excess",
           "soil_ph", "soil_oc_pct", "soil_clay_pct", "clay_x_dep",
           "momentum", "district_gap", "sd_log", "n_prev", "lag1_log_missing", "mean3_log_missing", "district_log_missing"]
    # v2.2 feature groups (each group's benefit is tested separately, scripts/20_v22_development.py)
    GROUPS = {
        "rain": ["rain_dep_pct", "log_rain_ratio", "rain_deficit", "rain_excess", "rainfed_x_dep"],
        "nasa": ["t2m_anom", "tmax_anom", "tmin_winter_anom", "rh_anom", "srad_anom", "gwr_anom", "heat_excess"],
        "soil": ["soil_ph", "soil_oc_pct", "soil_clay_pct", "clay_x_dep"],
        "hist": ["momentum", "district_gap", "sd_log", "n_prev", "lag1_log_missing", "mean3_log_missing", "district_log_missing"],
        "missing": ["rain_missing"],
        # agronomic rain response: drought harms more than surplus helps, scaled by the crop's rain dependence
        "agro": ["deficit_mag", "excess_mag", "rainfed_x_deficit", "kharif_x_dep"],
        "crop_rain": ["dep_x_" + c for c in ("Rice", "Wheat", "Maize", "Potato", "Sweet potato", "Sorghum", "Soybean", "Cassava")],
        "trend": ["trend_gap"],
    }

    def num_features(self) -> list:
        g = getattr(self, "groups", None)
        if g is None:
            return list(self.NUM)
        return [f for name in g for f in self.GROUPS[name]]

    # ---------------------------------------------------------------- features
    def _derive(self, df: pd.DataFrame) -> pd.DataFrame:
        from pramana import config as C
        crops = C.crop_config()["crops"]
        df = df.copy()
        for c in df.columns:
            if c not in ("crop", "season", "state", "window", "split", "record_category", "record_issue", "source") \
                    and df[c].dtype == object:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        x = pd.DataFrame(index=df.index)
        x["rain_dep_pct"] = df["rain_dep_pct"].clip(-90, 200)
        x["log_rain_ratio"] = np.log((df["rain_season_mm"] + 10) / (df["rain_normal_mm"] + 10))
        x["rain_deficit"] = (df["rain_dep_pct"] <= -20).astype(float)
        x["rain_excess"] = (df["rain_dep_pct"] >= 20).astype(float)
        rf = df["crop"].map(lambda c: crops[c].get("rainfed_dependency", 0.5)).astype(float)
        x["rainfed_x_dep"] = rf * x["rain_dep_pct"] / 100
        keys = list(zip(df["state"], df["window"]))
        for c in ANOM_COLS:
            clim = np.array([self.clim_[c].get(k, np.nan) for k in keys], dtype=float)
            x[c + "_anom"] = (df[c].to_numpy(dtype=float) - clim)
        heat = df["crop"].map(lambda c: crops[c].get("heat_threshold_tmax", 35)).astype(float)
        x["heat_excess"] = np.maximum(df["tmax"].to_numpy(dtype=float) - heat, 0)
        for c in ("soil_ph", "soil_oc_pct", "soil_clay_pct"):
            x[c] = df[c]
        x["clay_x_dep"] = df["soil_clay_pct"] * x["rain_dep_pct"] / 100
        x["momentum"] = df["lag1_log"] - df["mean3_log"]
        x["district_gap"] = df["district_log"] - df["mean3_log"]
        x["sd_log"] = df["sd_log"].fillna(df["crop"].map(self.sd_med_)).fillna(0.15)
        if getattr(self, "groups", None) is not None:
            dep = df["rain_dep_pct"].clip(-90, 200) / 100
            x["rain_missing"] = df["rain_dep_pct"].isna().astype(float)
            x["deficit_mag"] = np.maximum(-dep, 0)
            x["excess_mag"] = np.maximum(dep - 0.2, 0)
            x["rainfed_x_deficit"] = rf * x["deficit_mag"]
            x["kharif_x_dep"] = (df["window"] == "KH").astype(float) * dep
            for c in ("Rice", "Wheat", "Maize", "Potato", "Sweet potato", "Sorghum", "Soybean", "Cassava"):
                x["dep_x_" + c] = (df["crop"] == c).astype(float) * dep
            x["trend_gap"] = (df["trend_log"] - df["mean3_log"]).clip(-1, 1)
        for c in ("n_prev", "lag1_log_missing", "mean3_log_missing", "district_log_missing"):
            x[c] = df[c]
        x["crop"], x["season"] = df["crop"].to_numpy(), df["season"].to_numpy()
        if self.use_state:
            x["state"] = df["state"].to_numpy()
        num = [c for c in x.columns if c not in ("crop", "season", "state")]
        x[num] = x[num].fillna(0.0)       # unseen state-window climatology -> anomaly treated as normal (0)
        return x

    def _cats(self):
        return ["crop", "season"] + (["state"] if self.use_state else [])

    def _pipe(self, loss="squared_error", alpha=0.5):
        pre = ColumnTransformer([("num", StandardScaler(), self.num_features()),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self._cats())])
        return Pipeline([("prep", pre), ("m", _learner(self.learner, self.params, loss, alpha))])

    def base_log(self, df: pd.DataFrame) -> np.ndarray:
        return df[BASELINES[self.baseline]].to_numpy(dtype=float)

    # ---------------------------------------------------------------- api
    def fit(self, train: pd.DataFrame, interval_alphas=(0.1, 0.9), fit_intervals: bool = True) -> "ResidualModel":
        self.clim_ = train.groupby(["state", "window"])[ANOM_COLS].mean()
        self.sd_med_ = train.groupby("crop")["sd_log"].median()
        X = self._derive(train)
        r = np.log(train["yield_t_ha"].to_numpy()) - self.base_log(train)
        self.point_ = self._pipe().fit(X, r)
        # interval: quantile gradient boosting on the residual target (heteroscedastic), whatever the point learner
        self.train_years_ = (int(train["year"].min()), int(train["year"].max()))
        if not fit_intervals:
            self.q_ = None
            return self
        q_learner = self.learner if self.learner in ("hgb", "gbr") else "gbr"
        self.q_ = [Pipeline([("prep", self._pipe().named_steps["prep"]),
                             ("m", _learner(q_learner, {} if q_learner != self.learner else self.params, "quantile", a))]).fit(X, r)
                   for a in interval_alphas]
        self.train_years_ = (int(train["year"].min()), int(train["year"].max()))
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return self.base_log(df) + self.shrink * self.point_.predict(self._derive(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df))

    def predict_interval(self, df: pd.DataFrame):
        X, b = self._derive(df), self.base_log(df)
        lo, hi = b + self.q_[0].predict(X), b + self.q_[1].predict(X)
        lo, hi = np.exp(np.minimum(lo, hi)), np.exp(np.maximum(lo, hi))
        return lo, hi

    def counterfactual_normal_weather(self, df: pd.DataFrame) -> np.ndarray:
        cf = df.copy()
        keys = list(zip(cf["state"], cf["window"]))
        for c in ANOM_COLS:
            normal = np.array([self.clim_[c].get(k, np.nan) for k in keys], dtype=float)
            cf[c] = np.where(np.isnan(normal), cf[c], normal)
        cf["rain_season_mm"] = cf["rain_normal_mm"].fillna(cf["rain_season_mm"])
        cf["rain_dep_pct"] = 0.0
        return self.predict(cf)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ape = np.abs(p - y) / y
    return {"n": len(y), "R2_pct": 100 * (1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
            "MAE_t_ha": float(np.mean(np.abs(p - y))), "RMSE_t_ha": float(math.sqrt(np.mean((p - y) ** 2))),
            "MAPE_pct": 100 * float(np.mean(ape)), "MdAPE_pct": 100 * float(np.median(ape)),
            "share_APE_gt_30_pct": 100 * float(np.mean(ape > 0.30)),
            "MALE": float(np.mean(np.abs(np.log(p) - np.log(y))))}
