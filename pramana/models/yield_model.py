"""Stage 3 - the yield models (the candidate generator that PRAMANA verifies).

Two feature sets, same learner (Gradient Boosting, the base paper's best model):

  baseline  the base paper's inputs, now at state level:
            crop + annual rainfall + annual mean temperature + national pesticide use
  enhanced  + state, season, year (technology trend), season-aligned rainfall and its
            departure from normal, season temperature / heat / cold extremes, humidity,
            solar radiation, root-zone soil wetness, soil properties

Both are trained on log(yield) so that errors are relative (a 1 t/ha miss matters
more for sorghum at 1 t/ha than for cassava at 30 t/ha); predictions are back-transformed.

The class also provides what the Yield Prediction Agent needs:
  * an 80% prediction interval from quantile gradient boosting (alpha 0.1 / 0.9)
  * an out-of-distribution score (how unusual the inputs are vs. the training data)
  * a counterfactual prediction under normal (climatological) weather, used by the
    Weather Agent to check that the model responds to drought/heat in the right direction
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

FEATURE_SETS = {
    "baseline": {
        "num": ["rain_annual_mm", "t2m_annual", "pesticides_national_t"],
        "cat": ["crop"],
        "params": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3},
    },
    # weather + soil, no recent yields (kept for the step-by-step comparison in stage 3)
    "weather_soil": {
        "num": ["year", "rain_season_mm", "rain_annual_mm", "rain_dep_pct", "t2m", "tmax", "tmin_winter",
                "rh", "srad", "gwr", "soil_ph", "soil_oc_pct", "soil_n_g_kg", "soil_clay_pct",
                "soil_sand_pct", "soil_cec", "pesticides_national_t"],
        "cat": ["crop", "state", "season"],
    },
    # PRAMANA's model: + recent official yields and the district expectation (earlier years only),
    # histogram-based gradient boosting (chosen on the validation years 2010-11)
    "enhanced": {
        "num": ["year", "rain_season_mm", "rain_annual_mm", "rain_dep_pct", "t2m", "tmax", "tmin_winter",
                "rh", "srad", "gwr", "soil_ph", "soil_oc_pct", "soil_n_g_kg", "soil_clay_pct",
                "soil_sand_pct", "soil_cec", "pesticides_national_t",
                "lag1_log", "mean3_log", "n_prev", "district_log", "lag1_log_missing", "mean3_log_missing",
                "district_log_missing"],
        "cat": ["crop", "state", "season"],
        "model": "hist_gbr",
    },
}
HIST_PARAMS = {"max_iter": 600, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 10}
# Weather columns replaced by climatology in the counterfactual "normal weather" prediction
WEATHER_COLS = ["t2m", "tmax", "tmin_winter", "rh", "srad", "gwr"]
OOD_NUMERIC = ["rain_season_mm", "rain_annual_mm", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr"]

DEFAULT_PARAMS = {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "min_samples_leaf": 5}


def _pipe(feature_set: str, loss: str = "squared_error", alpha: float = 0.9, params: dict | None = None) -> Pipeline:
    fs = FEATURE_SETS[feature_set]
    if fs.get("model") == "hist_gbr":
        pre = ColumnTransformer([
            ("num", StandardScaler(), fs["num"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), fs["cat"]),
        ])
        p = dict(HIST_PARAMS, **{k: v for k, v in (params or {}).items() if k in HIST_PARAMS})
        if "n_estimators" in (params or {}):
            p["max_iter"] = params["n_estimators"]
        kw = {"loss": "quantile", "quantile": alpha} if loss == "quantile" else {"loss": "squared_error"}
        gbr = HistGradientBoostingRegressor(random_state=SEED, early_stopping=False, **kw, **p)
        return Pipeline([("prep", pre), ("gbr", gbr)])
    pre = ColumnTransformer([
        ("num", StandardScaler(), fs["num"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), fs["cat"]),
    ])
    p = dict(fs.get("params", DEFAULT_PARAMS), **(params or {}))
    gbr = GradientBoostingRegressor(loss=loss, alpha=alpha, random_state=SEED, **p)
    return Pipeline([("prep", pre), ("gbr", gbr)])


@dataclass
class YieldModel:
    feature_set: str = "enhanced"
    params: dict = field(default_factory=dict)
    interval_alphas: tuple = (0.1, 0.9)

    # ------------------------------------------------------------------ training
    def fit(self, train: pd.DataFrame) -> "YieldModel":
        fs = FEATURE_SETS[self.feature_set]
        self.columns_ = fs["num"] + fs["cat"]
        y = np.log(train["yield_t_ha"].to_numpy())
        X = train[self.columns_]
        self.point_ = _pipe(self.feature_set, params=self.params).fit(X, y)
        lo, hi = self.interval_alphas
        q_params = dict(self.params, n_estimators=400)
        self.q_lo_ = _pipe(self.feature_set, loss="quantile", alpha=lo, params=q_params).fit(X, y)
        self.q_hi_ = _pipe(self.feature_set, loss="quantile", alpha=hi, params=q_params).fit(X, y)

        # out-of-distribution reference: standardized weather vectors of the training set
        self.ood_scaler_ = StandardScaler().fit(train[OOD_NUMERIC])
        Z = self.ood_scaler_.transform(train[OOD_NUMERIC])
        self.ood_k_ = 10
        self.ood_nn_ = NearestNeighbors(n_neighbors=self.ood_k_ + 1).fit(Z)
        d, _ = self.ood_nn_.kneighbors(Z)
        self.ood_ref_ = np.sort(d[:, 1:].mean(axis=1))          # leave-self-out distances
        self.seen_combos_ = set(zip(train["crop"], train["state"], train["season"]))

        # climatology per (state, window) from training years -> counterfactual weather
        self.climatology_ = train.groupby(["state", "window"])[WEATHER_COLS].mean()
        self.train_years_ = (int(train["year"].min()), int(train["year"].max()))
        return self

    # ------------------------------------------------------------------ prediction
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.point_.predict(df[self.columns_]))

    def predict_interval(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo = np.exp(self.q_lo_.predict(df[self.columns_]))
        hi = np.exp(self.q_hi_.predict(df[self.columns_]))
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def ood_score(self, df: pd.DataFrame) -> np.ndarray:
        """Percentile (0-1) of the record's kNN distance among training records; 1.0 if the
        crop-state-season combination was never seen in training."""
        Z = self.ood_scaler_.transform(df[OOD_NUMERIC].astype(float))
        d, _ = self.ood_nn_.kneighbors(Z, n_neighbors=self.ood_k_)
        dist = d.mean(axis=1)
        pct = np.searchsorted(self.ood_ref_, dist, side="right") / len(self.ood_ref_)
        unseen = np.array([(c, s, se) not in self.seen_combos_ for c, s, se in zip(df["crop"], df["state"], df["season"])])
        return np.where(unseen, 1.0, pct)

    def counterfactual_normal_weather(self, df: pd.DataFrame) -> np.ndarray:
        """Prediction for the same record with weather set to its state-season normal."""
        cf = df.copy()
        keys = list(zip(cf["state"], cf["window"]))
        for col in WEATHER_COLS:
            normal = np.array([self.climatology_[col].get(k, np.nan) for k in keys], dtype=float)
            cf[col] = np.where(np.isnan(normal), cf[col], normal)
        if "rain_normal_mm" in cf:
            cf["rain_season_mm"] = cf["rain_normal_mm"].fillna(cf["rain_season_mm"])
            cf["rain_dep_pct"] = 0.0
        return self.predict(cf)

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "YieldModel":
        return joblib.load(path)
