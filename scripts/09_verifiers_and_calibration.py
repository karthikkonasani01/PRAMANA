"""Phases 4-5 - compare verifiers V0-V8 on rolling-origin OOF cases (2004-2011) and calibrate the v2 engine.

All learned verifiers are evaluated with leave-one-year-out (LOYO) fitting inside the OOF years, so every
OOF risk is out-of-sample. The benchmark years 2012-2014 are not used here.

Selection rule (fixed in advance): highest LOYO AUROC (reliable vs unreliable); any verifier within 1.0
AUROC point of the best counts as tied; among ties the simplest wins (fixed order below).
Threshold rule: tau_flag = lowest risk threshold whose false rejection of reliable cases (vetoes included)
is <= 5%; tau_accept = the threshold <= tau_flag giving the largest acceptance among those with <= 10%
unreliable cases among accepted. Both on LOYO risks of real OOF cases only (no synthetic cases).

Outputs: reports/tables/p4_*.csv|json, p5_*.csv|json, reports/figures/p4_*.png, p5_*.png,
         models/engine_v2.yaml, models/risk_model_v2.joblib, models/pramana_v2.joblib
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pramana.serialization import load_model, save_model  # noqa: E402,F401
from pramana import config as C  # noqa: E402
from pramana.engine import EngineSettings, VerificationEngine  # noqa: E402
from pramana.engine.v2 import FUSION_FEATURES, EvidenceRiskModel, FusionModel, TwoPartEngine, V2Settings, raw_features  # noqa: E402
from pramana.pipeline import Pramana  # noqa: E402

T, F = C.REPORTS / "tables", C.REPORTS / "figures"
SIMPLICITY = ["V2 historical only", "V3 conformal only", "V5 historical + uncertainty (confidence-aware ACS)",
              "V6 learned fusion (logistic)", "V7 monolithic single verifier (logistic, raw evidence)",
              "V1 v1 weighted ACS", "V4 rules only", "V8 isolation forest"]
RAW = ["rain_dep_pct", "t2m", "tmax", "tmin_winter", "rh", "srad", "gwr", "soil_ph", "soil_oc_pct", "soil_clay_pct",
       "sd_log", "n_prev", "lag1_log_missing", "district_log_missing"]


def v1_engine() -> VerificationEngine:
    import yaml
    cal = yaml.safe_load((C.MODELS_DIR / "engine_calibrated.yaml").read_text())
    return VerificationEngine(EngineSettings.from_config(accept_threshold=cal["accept_threshold"], flag_threshold=cal["flag_threshold"]))


def aurc(risk: np.ndarray, ape: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(ape[order]) / np.arange(1, len(ape) + 1)
    return float(100 * cum.mean())


def loyo(o: pd.DataFrame, fit_predict) -> np.ndarray:
    out = np.full(len(o), np.nan)
    for yr in sorted(o["year"].unique()):
        tr, te = (o["year"] != yr).to_numpy(), (o["year"] == yr).to_numpy()
        out[te] = fit_predict(tr, te)
    return out


def calibrate(risk, veto, sufficient, label, max_frr=0.05, max_unrel=0.10):
    rel, unrel = label == "reliable", label == "unreliable"
    grid = np.unique(np.round(np.concatenate([risk, [0.0, 1.0]]), 4))
    tau_flag = None
    for t in grid:                                       # lowest threshold meeting the false-rejection rule
        if np.mean((veto | (risk >= t))[rel]) <= max_frr:
            tau_flag = float(t)
            break
    best, tau_acc = (-1, None), None
    for t in grid[grid <= tau_flag]:
        acc = (~veto) & (risk < tau_flag) & (risk <= t) & sufficient
        if acc.sum() == 0:
            continue
        share_unrel = unrel[acc].mean()
        if share_unrel <= max_unrel and acc.mean() > best[0]:
            best, tau_acc = (acc.mean(), share_unrel), float(t)
    return tau_flag, tau_acc


def decision_metrics(dec, label, ape):
    rel, unrel = label == "reliable", label == "unreliable"
    acc, flag, rev = dec == "ACCEPT", dec == "FLAG", dec == "REVIEW"
    tp = (flag & unrel).sum()
    prec = tp / max(flag.sum(), 1)
    rec = tp / max(unrel.sum(), 1)
    return {"n": len(dec), "accept_pct": 100 * acc.mean(), "review_pct": 100 * rev.mean(), "flag_pct": 100 * flag.mean(),
            "false_rejection_pct (reliable flagged / reliable)": 100 * flag[rel].mean(),
            "false_acceptance_pct (unreliable accepted / unreliable)": 100 * acc[unrel].mean(),
            "unreliable_among_accepted_pct": 100 * unrel[acc].mean() if acc.any() else np.nan,
            "flag_precision_pct": 100 * prec, "flag_recall_pct": 100 * rec,
            "flag_f1_pct": 100 * (2 * prec * rec / (prec + rec) if prec + rec else 0.0),
            "MAPE_accepted_pct": 100 * ape[acc].mean() if acc.any() else np.nan, "MAPE_all_pct": 100 * ape.mean()}


def main():
    o = pd.read_csv(T / "p4_oof_cases.csv.gz")
    d = pd.read_csv(C.INTEGRATED)
    lab, ape = o["label"].to_numpy(), o["ape"].to_numpy()
    y01 = (lab == "unreliable").astype(int)
    fitmask = lab != "borderline"

    risks = {"V0 no verification": np.zeros(len(o))}
    v1 = v1_engine().score_table(o)
    risks["V1 v1 weighted ACS"] = 1 - v1["acs"].to_numpy()
    risks["V2 historical only"] = (1 - o["s_historical"]).fillna(0.5).to_numpy()
    risks["V3 conformal only"] = o["rel_width"].to_numpy()
    risks["V4 rules only"] = (10 * o["n_critical"] + o["n_warning"]).to_numpy().astype(float)
    hist = o["c_historical"] * o["s_historical"].fillna(0.5) + (1 - o["c_historical"]) * 0.5
    risks["V5 historical + uncertainty (confidence-aware ACS)"] = (1 - hist + 0.1 * o["u_model"] + 0.1 * np.clip((o["ood"] - 0.9) / 0.09, 0, 1)).to_numpy()

    # V6 fusion: choose C by LOYO log-loss, then LOYO risks
    cands = {}
    for c in (0.01, 0.1, 1.0, 10.0):
        r = loyo(o, lambda tr, te, c=c: FusionModel(C=c).fit(o[tr & fitmask], y01[tr & fitmask]).predict_risk(o[te]))
        cands[c] = log_loss(y01[fitmask], np.clip(r[fitmask], 1e-6, 1 - 1e-6))
    C_best = min(cands, key=cands.get)
    risks["V6 learned fusion (logistic)"] = loyo(o, lambda tr, te: FusionModel(C=C_best).fit(o[tr & fitmask], y01[tr & fitmask]).predict_risk(o[te]))
    # fusion feature-group ablation (LOYO)
    abl = {}
    groups = {"all features": FUSION_FEATURES,
              "without crop/weather/soil agents": [f for f in FUSION_FEATURES if f not in ("crop_req_inconsistency", "weather_inconsistency", "soil_inconsistency", "weather_stress")],
              "historical + uncertainty only": ["hist_inconsistency", "hist_confidence", "hist_deviation", "log_rel_width", "ood"],
              "without historical": [f for f in FUSION_FEATURES if not f.startswith("hist")],
              "without uncertainty": [f for f in FUSION_FEATURES if f not in ("log_rel_width", "ood")]}
    for g, feats in groups.items():
        r = loyo(o, lambda tr, te, feats=feats: FusionModel(features=feats, C=C_best).fit(o[tr & fitmask], y01[tr & fitmask]).predict_risk(o[te]))
        abl[g] = {"LOYO_AUROC_pct": 100 * roc_auc_score(y01[fitmask], r[fitmask]), "LOYO_AURC": aurc(r, ape),
                  "features": ", ".join(feats)}
    pd.DataFrame(abl).T.reset_index().rename(columns={"index": "fusion features"}).to_csv(T / "p4_fusion_feature_ablation.csv", index=False)

    mono_c = {}
    for c in (0.01, 0.1, 1.0, 10.0):
        r = loyo(o, lambda tr, te, c=c: EvidenceRiskModel(C=c).fit(o[tr & fitmask], y01[tr & fitmask]).predict_risk(o[te]))
        mono_c[c] = log_loss(y01[fitmask], np.clip(r[fitmask], 1e-6, 1 - 1e-6))
    C_mono = min(mono_c, key=mono_c.get)
    risks["V7 monolithic single verifier (logistic, raw evidence)"] = loyo(
        o, lambda tr, te: EvidenceRiskModel(C=C_mono).fit(o[tr & fitmask], y01[tr & fitmask]).predict_risk(o[te]))
    X = raw_features(o)
    X = X.fillna(X.median())
    risks["V8 isolation forest"] = loyo(o, lambda tr, te: -IsolationForest(random_state=0, n_estimators=300).fit(X[tr]).score_samples(X[te]))

    rows = []
    for k, r in risks.items():
        row = {"verifier": k, "LOYO_AUROC_pct": np.nan if k.startswith("V0") else 100 * roc_auc_score(y01[fitmask], r[fitmask]),
               "AURC_MAPE_pct": aurc(r, ape) if not k.startswith("V0") else 100 * ape.mean()}
        if k.startswith(("V6", "V7")):
            row["Brier"] = brier_score_loss(y01[fitmask], r[fitmask])
        rows.append(row)
    comp = pd.DataFrame(rows)

    # selection
    ranked = comp.dropna(subset=["LOYO_AUROC_pct"])
    best = ranked["LOYO_AUROC_pct"].max()
    tied = ranked[ranked["LOYO_AUROC_pct"] >= best - 1.0].copy()
    tied["simplicity"] = tied["verifier"].map(SIMPLICITY.index)
    chosen = tied.sort_values("simplicity").iloc[0]["verifier"]

    veto = np.zeros(len(o), bool)
    for a in ("historical", "crop_requirement", "weather", "soil"):
        veto |= o[f"crit_{a}"].astype(bool).to_numpy()
    sufficient = (o["c_historical"].to_numpy() >= 0.3) & (o["ood"].to_numpy() < 1.0)

    # paired clustered bootstrap of AUROC differences (chosen vs others)
    gidx = list(o.groupby(["crop", "state", "season"]).indices.values())
    rng0 = np.random.default_rng(3)
    diffs = {k: [] for k in risks if not k.startswith("V0") and k != chosen}
    for _ in range(1000):
        idx = np.concatenate([gidx[i] for i in rng0.integers(0, len(gidx), len(gidx))])
        idx = idx[fitmask[idx]]
        a0 = roc_auc_score(y01[idx], risks[chosen][idx])
        for k in diffs:
            diffs[k].append(a0 - roc_auc_score(y01[idx], risks[k][idx]))
    pd.DataFrame([{"comparison": f"{chosen} minus {k}", "AUROC_diff_pts": 100 * np.mean(v),
                   "ci_lo": 100 * np.percentile(v, 2.5), "ci_hi": 100 * np.percentile(v, 97.5)} for k, v in diffs.items()]
                 ).to_csv(T / "p4_auroc_difference_bootstrap.csv", index=False)

    # ---------------------------------------------------------------- final engine (Phase 5)
    final_risk = risks[chosen]
    probabilistic = chosen.startswith(("V6", "V7"))
    base_rate = float(y01.mean())
    tau_flag, tau_acc_targets = calibrate(final_risk, veto, sufficient, lab)
    # ACCEPT rule: the two design targets alone leave no REVIEW band (tau_accept = tau_flag), so ACCEPT additionally
    # requires the estimated risk to be below the base rate of unreliable predictions in the OOF years
    tau_acc = min(base_rate, tau_flag) if probabilistic else tau_acc_targets
    # ---------------------------------------------------------------- matched comparison + frozen bundle
    from pramana.evaluation.verifiers import NAMES, VerifierBundle, fit_isolation
    key_of = {v: k for k, v in NAMES.items()}
    bundle = VerifierBundle()
    acc_target = None
    dec_rows = []
    order = [chosen] + [k for k in risks if k != chosen]
    for name in order:
        k, r = key_of[name], risks[name]
        if k == "V0":
            dec = np.full(len(o), "ACCEPT", dtype=object)
        elif k == "V1":
            dec = v1["decision"].to_numpy()
        else:
            prob = k in ("V6", "V7")
            lo, hi = float(np.nanmin(r)), float(np.nanmax(r))
            rr = r if prob else (r - lo) / (hi - lo + 1e-12)
            tf, _ = calibrate(rr, veto, sufficient, lab)
            elig = (~veto) & (rr < tf) & sufficient
            if name == chosen:
                ta = min(base_rate, tf)
                acc_target = float(np.mean(elig & (rr <= ta)))
            else:   # matched acceptance coverage: same OOF acceptance as the chosen engine
                cand_t = np.sort(rr[elig])
                kk = int(round(acc_target * len(o)))
                ta = float(cand_t[min(max(kk - 1, 0), len(cand_t) - 1)]) if len(cand_t) else -1.0
            bundle.norm[k], bundle.thresholds[k] = (lo, hi), (tf, ta)
            dec = np.where(veto | (rr >= tf), "FLAG", np.where((rr <= ta) & sufficient, "ACCEPT", "REVIEW"))
        dec_rows.append({"verifier": name, **decision_metrics(dec, lab, ape)})
    bundle.models["V6"] = FusionModel(C=C_best).fit(o[fitmask], y01[fitmask])
    bundle.models["V7"] = EvidenceRiskModel(C=C_mono).fit(o[fitmask], y01[fitmask])
    bundle.models["V8"], bundle.iso_fill = fit_isolation(o)
    save_model(bundle, C.MODELS_DIR / "verifier_bundle_v2.joblib")
    comp = comp.merge(pd.DataFrame(dec_rows), on="verifier")
    comp.to_csv(T / "p4_verifier_comparison_oof.csv", index=False)

    variants = []
    for name, suff, corr, rule in (("chosen: targets + base-rate ACCEPT + minimum evidence", sufficient, False, "base"),
                                   ("design targets only (no base-rate rule)", sufficient, False, "targets"),
                                   ("no minimum-evidence rule", np.ones(len(o), bool), False, "base"),
                                   ("with corroboration rule (>=2 warning agents -> REVIEW)", sufficient, True, "base")):
        tf, ta = calibrate(final_risk, veto, suff, lab)
        if rule == "base" and probabilistic:
            ta = min(base_rate, tf)
        ta_eff = -1 if ta is None else ta
        dec = np.where(veto | (final_risk >= tf), "FLAG", np.where((final_risk <= ta_eff) & suff, "ACCEPT", "REVIEW"))
        if corr:
            nw = sum(o[f"warn_{a}"].astype(bool).astype(int) for a in ("historical", "crop_requirement", "weather", "soil")).to_numpy()
            dec = np.where((dec == "ACCEPT") & (nw >= 2), "REVIEW", dec)
        variants.append({"variant": name, "tau_flag": tf, "tau_accept": ta, **decision_metrics(dec, lab, ape)})
    pd.DataFrame(variants).to_csv(T / "p5_rule_variants_oof.csv", index=False)

    # bootstrap threshold uncertainty (resample crop-state-season series)
    groups_idx = list(o.groupby(["crop", "state", "season"]).indices.values())
    rng = np.random.default_rng(5)
    bt = []
    for _ in range(500):
        idx = np.concatenate([groups_idx[i] for i in rng.integers(0, len(groups_idx), len(groups_idx))])
        tf, ta = calibrate(final_risk[idx], veto[idx], sufficient[idx], lab[idx])
        if probabilistic:
            ta = min(float(y01[idx].mean()), tf)
        bt.append({"tau_flag": tf, "tau_accept": ta})
    bt = pd.DataFrame(bt)
    bt.to_csv(T / "p5_threshold_bootstrap.csv", index=False)

    # threshold sensitivity curves + risk-coverage
    grid = np.linspace(0, 1, 101)
    sens = []
    for t in grid:
        acc = (~veto) & (final_risk <= t) & sufficient
        sens.append({"threshold": t, "accept_pct": 100 * acc.mean(), "unreliable_among_accepted_pct": 100 * (lab[acc] == "unreliable").mean() if acc.any() else np.nan,
                     "false_rejection_pct_if_flag_at_t": 100 * np.mean((veto | (final_risk >= t))[lab == "reliable"]),
                     "flag_recall_pct_if_flag_at_t": 100 * np.mean((veto | (final_risk >= t))[lab == "unreliable"])})
    sens = pd.DataFrame(sens)
    sens.to_csv(T / "p5_threshold_sensitivity_oof.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(sens.threshold, sens.false_rejection_pct_if_flag_at_t, label="false rejection if FLAG at t")
    ax[0].plot(sens.threshold, sens.flag_recall_pct_if_flag_at_t, label="unreliable flagged if FLAG at t")
    ax[0].plot(sens.threshold, sens.unreliable_among_accepted_pct, label="unreliable among accepted if ACCEPT <= t")
    ax[0].plot(sens.threshold, sens.accept_pct, label="accepted if ACCEPT <= t")
    for t, s in ((tau_flag, "tau_flag"), (tau_acc, "tau_accept")):
        if t is not None:
            ax[0].axvline(t, color="k", ls="--", lw=0.8); ax[0].text(t, 95, s, fontsize=8)
    ax[0].axhline(5, color="grey", lw=0.5); ax[0].axhline(10, color="grey", lw=0.5)
    ax[0].set_xlabel("risk threshold"); ax[0].set_ylabel("%"); ax[0].legend(fontsize=7); ax[0].set_title("OOF 2004-2011, chosen verifier", fontsize=9)
    for k in ["V1 v1 weighted ACS", "V2 historical only", "V3 conformal only", chosen]:
        r = risks[k]
        order = np.argsort(r, kind="mergesort")
        cov = np.arange(1, len(r) + 1) / len(r)
        ax[1].plot(100 * cov, 100 * np.cumsum(ape[order]) / np.arange(1, len(r) + 1), label=k)
    ax[1].set_xlabel("coverage % (lowest risk first)"); ax[1].set_ylabel("MAPE of covered cases %"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "p5_thresholds_and_risk_coverage_oof.png", dpi=130); plt.close(fig)

    # reliability diagram for the fusion probabilities (LOYO)
    if probabilistic:
        r = final_risk[fitmask]; yy = y01[fitmask]
        bins = np.quantile(r, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(r, bins[1:-1]), 0, 9)
        rel = pd.DataFrame({"bin": idx, "pred": r, "obs": yy}).groupby("bin").agg(mean_predicted=("pred", "mean"), observed_rate=("obs", "mean"), n=("obs", "size"))
        rel.to_csv(T / "p5_fusion_reliability_oof.csv")

    # ---------------------------------------------------------------- fit final objects on all OOF cases
    if chosen.startswith("V7"):
        risk_model = EvidenceRiskModel(C=C_mono).fit(o[fitmask], y01[fitmask])
    elif chosen.startswith("V6"):
        risk_model = FusionModel(C=C_best).fit(o[fitmask], y01[fitmask])
    else:
        raise SystemExit(f"{chosen} selected: add a non-probabilistic risk wrapper before continuing")
    settings = V2Settings(tau_accept=tau_acc if tau_acc is not None else 0.0, tau_flag=tau_flag)
    save_model(risk_model, C.MODELS_DIR / "risk_model_v2.joblib")
    settings.to_yaml(C.MODELS_DIR / "engine_v2.yaml", extra={
        "verifier": chosen, "risk_model_C": C_mono if chosen.startswith("V7") else C_best,
        "risk_model_coefficients": risk_model.coefficients(), "oof_base_rate_unreliable": base_rate,
        "tau_accept_targets_only": tau_acc_targets,
        "calibrated_on": "rolling-origin OOF real cases, target years 2004-2011 (LOYO risks)",
        "threshold_bootstrap_p5_p95": {"tau_flag": bt["tau_flag"].quantile([0.05, 0.95]).round(4).tolist(),
                                       "tau_accept": bt["tau_accept"].dropna().quantile([0.05, 0.95]).round(4).tolist(),
                                       "share_bootstrap_with_feasible_accept": float(bt["tau_accept"].notna().mean())}})

    # final Pramana v2 object: M6 predictor (train 1997-2009, conformal 2010-11), v2 agents, v2 engine
    pr = Pramana("residual").fit(d)
    pr.engine_v2 = TwoPartEngine(risk_model, settings)
    pr.version = "2.0"
    pr.save(C.MODELS_DIR / "pramana_v2.joblib")

    summary = {"chosen_verifier": chosen, "tie_rule": "within 1.0 AUROC point of best -> simplest", "fusion_C": C_best,
               "fusion_C_logloss": cands, "mono_C": C_mono, "mono_C_logloss": mono_c, "tau_flag": tau_flag, "tau_accept": tau_acc,
               "tau_accept_targets_only": tau_acc_targets, "oof_base_rate_unreliable": base_rate,
               "oof_cases": int(len(o)), "labels": o["label"].value_counts().to_dict()}
    (T / "p5_calibration_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=1, default=float))
    print(comp[["verifier", "LOYO_AUROC_pct", "AURC_MAPE_pct", "accept_pct", "review_pct", "flag_pct",
                "false_rejection_pct (reliable flagged / reliable)", "unreliable_among_accepted_pct", "flag_recall_pct"]].round(1).to_string(index=False))
    print(pd.DataFrame(abl).T[["LOYO_AUROC_pct", "LOYO_AURC"]].round(2).to_string())
    print(pd.DataFrame(variants).round(2).to_string(index=False))
    print(bt.describe().round(4).to_string())
    print(pd.read_csv(T / "p4_auroc_difference_bootstrap.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
