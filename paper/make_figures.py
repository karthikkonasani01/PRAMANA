"""Figures for the PRAMANA manuscript, generated ONLY from saved result tables (no model is fitted here).

Sources
  reports/tables/v23_regression/cases_model_predictions.csv.gz  frozen v2.3 engine and recorded v2.2 on 2018-2022
  reports/tables/v22_final/cases_pred.csv.gz                     history inputs of the 2018-2022 cases
  reports/tables/final/independent_cases_pred.csv.gz             frozen v2.3 on 2023-24 / 2024-25 (132 records)
  reports/tables/post_validation/policyA.json                    pre-registered coverage share (0.74)
Outputs: paper/figures/*.pdf and paper/figures/figure_data.json (every plotted summary number, for the audit).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "reports" / "tables"
OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, GRAY, INK = "#2F6DB5", "#C2571A", "#9A9A9A", "#222222"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.4, "pdf.fonttype": 42, "axes.edgecolor": "#555555",
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": INK, "text.color": INK})


def load():
    f = pd.read_csv(T / "v23_regression" / "cases_model_predictions.csv.gz")
    v23 = f[f.candidate == "v2.3 (frozen engine)"].reset_index(drop=True)
    v22 = f[f.candidate == "V0 v2.2 (recorded)"].reset_index(drop=True)
    i = pd.read_csv(T / "final" / "independent_cases_pred.csv.gz", low_memory=False)
    i = i.loc[:, ~i.columns.duplicated()]
    ind = pd.DataFrame({"ape": (i["y_pred"] / i["yield_t_ha"] - 1).abs(), "risk": i["v23_risk"],
                        "veto": i["v23_veto"].astype(bool), "decision": i["v23_decision"], "year": i["year"]})
    return v23, v22, ind


def score(t):
    return np.where(t["veto"].astype(bool), 1.0, t["risk"].to_numpy(float))


def fa_curve(t):
    """false acceptance (share of unreliable accepted) when the lowest-risk share c is accepted."""
    y = t["ape"].to_numpy() > 0.3
    o = np.argsort(score(t), kind="stable")
    cov = np.arange(0, len(t) + 1) / len(t)
    fa = np.concatenate([[0], np.cumsum(y[o])]) / y.sum()
    return cov, fa


def policy_point(t):
    y = t["ape"].to_numpy() > 0.3
    a = t["decision"].to_numpy() == "ACCEPT"
    return a.mean(), (a & y).sum() / y.sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v23, v22, ind = load()
    data = {}
    # ---------------- Fig. 3: ROC + false acceptance vs coverage
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.45))
    a = ax[0]
    a.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls=":")
    for t, lab, c, ls in ((v23, "v2.3, 2018–22", BLUE, "-"), (v22, "v2.2, 2018–22", BLUE, "--"),
                          (ind, "v2.3, 2023–25", ORANGE, "-")):
        y = t["ape"].to_numpy() > 0.3
        fpr, tpr, _ = roc_curve(y, score(t))
        auc = roc_auc_score(y, score(t))
        a.plot(fpr, tpr, color=c, ls=ls, label=f"{lab} (AUROC {100 * auc:.1f})")
        data[f"auroc_{lab}"] = round(100 * auc, 2)
    a.set_xlabel("False-positive rate (reliable cases)")
    a.set_ylabel("True-positive rate (unreliable cases)")
    a.set_title("(a) Ranking of unreliable predictions", loc="left")
    a.legend(frameon=False, loc="lower right")
    a.set_xlim(0, 1); a.set_ylim(0, 1.01)
    b = ax[1]
    share = json.loads((T / "post_validation" / "policyA.json").read_text())["selected_share"]
    res = pd.read_csv(T / "post_validation" / "policyA_results.csv")
    for t, lab, c, key in ((v23, "2018–22", BLUE, "benchmark"), (ind, "2023–25", ORANGE, "independent")):
        cov, fa = fa_curve(t)
        b.plot(100 * cov, 100 * fa, color=c, label=f"frozen v2.3 risk ranking, {lab}")
        pc, pf = policy_point(t)
        b.plot(100 * pc, 100 * pf, "o", ms=6.5, mfc=c, mec="white", mew=0.8, zorder=5)
        r = res[res.period.str.startswith(key) & res.policy.str.startswith("coverage")].iloc[0]
        b.plot(r.coverage_pct, r.false_acceptance_pct, "s", ms=6.5, mfc="white", mec=c, mew=1.4, zorder=5)
        data[f"policy_point_{lab}"] = [round(100 * pc, 2), round(100 * pf, 2)]
        data[f"coverage_policy_point_{lab}"] = [round(r.coverage_pct, 2), round(r.false_acceptance_pct, 2)]
    b.axhline(40, color=GRAY, lw=0.8, ls=":")
    b.text(2, 41.5, "target 40%", color="#666666", fontsize=6.5)
    b.plot([], [], "o", ms=5, mfc="#555555", mec="white", label="v2.3 threshold policy")
    b.plot([], [], "s", ms=5, mfc="white", mec="#555555", mew=1.2, label=f"coverage policy (share {share:.2f})")
    b.set_xlabel("Acceptance coverage (%)")
    b.set_ylabel("False acceptance (%)")
    b.set_title("(b) False acceptance vs. coverage", loc="left")
    b.set_xlim(0, 100); b.set_ylim(0, 100)
    b.legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig_roc_coverage.pdf", bbox_inches="tight")
    plt.close(fig)
    # ---------------- Fig. 4: where unreliable predictions occur (frozen v2.3, 2018-2022)
    B = pd.read_csv(T / "v22_final" / "cases_pred.csv.gz", low_memory=False)[["state", "crop", "season", "year", "in_sd_log", "in_mean3_log"]]
    g = v23.merge(B, on=["state", "crop", "season", "year"], how="left")
    assert len(g) == 1020 and g["in_mean3_log"].notna().all()
    y = g["ape"].to_numpy() > 0.3
    acc = g["decision"].to_numpy() == "ACCEPT"
    shock = (np.log(g["yield_t_ha"]) - g["in_mean3_log"]).abs().to_numpy() > np.log(1.3)
    g["vq"] = pd.qcut(g["in_sd_log"].rank(method="first"), 4, labels=["Q1\nstable", "Q2", "Q3", "Q4\nvolatile"])
    rows = []
    for q, h in g.groupby("vq", observed=True):
        yy, aa = h["ape"].to_numpy() > 0.3, h["decision"].to_numpy() == "ACCEPT"
        rows.append({"group": q, "n": len(h), "unreliable": int(yy.sum()), "rate": 100 * yy.mean(),
                     "fa": 100 * (aa & yy).sum() / yy.sum()})
    vq = pd.DataFrame(rows)
    sh = {"shock_cases": int(shock.sum()), "unreliable_in_shock": int((y & shock).sum()), "unreliable_total": int(y.sum()),
          "unreliable_rate_shock_pct": round(100 * y[shock].mean(), 2), "unreliable_rate_noshock_pct": round(100 * y[~shock].mean(), 2),
          "auroc_within_shock": round(100 * roc_auc_score(y[shock], score(g)[shock]), 2),
          "fa_shock_pct": round(100 * (acc & y & shock).sum() / (y & shock).sum(), 2)}
    data["volatility_quartiles"] = vq.round(2).to_dict("records")
    data["shock"] = sh
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.25, 1]})
    a = ax[0]
    x = np.arange(len(vq))
    w = 0.38
    b1 = a.bar(x - w / 2, vq["rate"], w, color=BLUE, label="unreliable rate (% of cases)")
    b2 = a.bar(x + w / 2, vq["fa"], w, color=ORANGE, label="false acceptance (% of unreliable)")
    for bars in (b1, b2):
        for r in bars:
            a.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.0f}", ha="center", fontsize=6.5)
    a.set_xticks(x, vq["group"].astype(str))
    a.set_ylabel("%"); a.set_ylim(0, 128); a.set_yticks([0, 20, 40, 60, 80, 100])
    a.set_title("(a) By historical volatility quartile (sd of log yield)", loc="left")
    a.legend(frameon=False, loc="upper left", fontsize=6.5, ncol=2, handlelength=1.2, columnspacing=1.0)
    b = ax[1]
    labels = ["yield moved\n>30% from 3-yr mean", "yield within\n30% of 3-yr mean"]
    n_shock, n_ok = int(shock.sum()), int((~shock).sum())
    u_shock, u_ok = int((y & shock).sum()), int((y & ~shock).sum())
    bars = b.barh([1, 0], [u_shock, u_ok], color=[ORANGE, BLUE], height=0.55)
    for yy_, v, n in ((1, u_shock, n_shock), (0, u_ok, n_ok)):
        b.text(v + 1, yy_, f"{v} of {n} cases", va="center", fontsize=6.5)
    b.set_yticks([1, 0], labels)
    b.set_xlabel("Unreliable predictions (APE > 30%)")
    b.set_xlim(0, 95)
    b.set_title(f"(b) {u_shock} of {int(y.sum())} unreliable cases are yield shocks", loc="left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_failure.pdf", bbox_inches="tight")
    plt.close(fig)
    (OUT / "figure_data.json").write_text(json.dumps(data, indent=1, default=str))
    print(json.dumps(data, indent=1, default=str))


if __name__ == "__main__":
    main()
