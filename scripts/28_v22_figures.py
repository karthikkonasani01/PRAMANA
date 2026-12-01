"""v2.2 report figures from the generated tables (reports/figures/v22/). Palette: validated categorical slots 1-4."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "reports" / "tables", ROOT / "reports" / "figures" / "v22"
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def prediction():
    dev = pd.read_csv(T / "v22" / "predictor_summary.csv", index_col=0)["MALE"]
    fin = pd.read_csv(T / "v22_final" / "prediction_metrics.csv")
    fin = fin[fin.years.str.contains("-")].set_index("model")["MALE"]
    rows = [("Last year's yield (M1)", dev["M1 persistence"], fin["M1 persistence"]),
            ("3-year mean (M2)", dev["M2 3-year mean"], fin["M2 3-year mean"]),
            ("v2.1 predictor (M6)", dev["M6 v2.1 (full inputs)"], fin["M6 v2.1 (frozen)"]),
            ("v2.2 predictor (M6-H)", dev["M6 hist"], fin["M6-H (v2.2, frozen)"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (title, k) in zip(axes, [("Development, rolling origin 2004-2017", 1), ("Final untouched test 2018-2022", 2)]):
        names = [r[0] for r in rows]; vals = [r[k] for r in rows]
        ax.barh(names, vals, color=[S[0] if "v2.2" in n else "#9dc8f7" for n in names], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.002, i, f"{v:.3f}", va="center", color=INK, fontsize=9)
        ax.set_title(title, color=INK, fontsize=10, loc="left"); ax.set_xlim(0, max(vals) * 1.18)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("mean |log error| (lower is better)"); axes[1].set_xlabel("mean |log error| (lower is better)")
    fig.tight_layout(); fig.savefig(F / "prediction_error.png", dpi=160); plt.close(fig)


def coverage():
    dev = pd.read_csv(T / "v22" / "interval_coverage_by_year.csv", index_col=0).loc["N5"]
    fin = pd.read_csv(T / "v22_final" / "interval_coverage.csv").set_index("group")
    fy = {int(g.split("=")[1]): fin.loc[g, "coverage"] for g in fin.index if g.startswith("year=")}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    xs = [int(x) for x in dev.index] + sorted(fy)
    ys = list(dev.values) + [fy[k] for k in sorted(fy)]
    ax.axhline(0.8, color=INK2, lw=1, ls="--"); ax.text(2007.7, 0.783, "nominal 80%", color=INK2, fontsize=9)
    ax.axvspan(2017.5, 2022.5, color="#f2f2f2", zorder=0); ax.text(2018, 0.62, "final test (untouched)", color=INK2, fontsize=9)
    ax.plot(xs, ys, color=S[0], lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate("2015 drought year", (2015, dev["2015"]), xytext=(2012.6, 0.62), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK2})
    v21 = fin.loc["v2.1 interval (frozen, CQR)", "coverage"]
    ax.scatter([2022.3], [v21], color=S[1], marker="D", s=30, zorder=3)
    ax.text(2022.1, v21 - 0.035, f"v2.1 interval, 2018-22: {v21:.0%}", color=INK, fontsize=9, ha="right")
    ax.set_ylim(0.58, 1.0); ax.set_ylabel("share of official yields inside"); ax.set_xticks(xs)
    ax.set_title("v2.2 normalised conformal 80% interval: coverage by year", color=INK, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(F / "interval_coverage.png", dpi=160); plt.close(fig)


def calibration():
    c = pd.read_csv(T / "v22" / "risk_calibration_curve.csv")
    lab = {"risk_cond": "conditional target (v2.1)", "risk_all": "all cases (binary)", "risk_3class": "three-class (v2.2)"}
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 0.8], [0, 0.8], color=INK2, lw=1, ls="--")
    for i, k in enumerate(lab):
        g = c[c.risk_model == k]
        ax.plot(g.mean_predicted, g.observed_rate, color=S[i], lw=2, marker="o", ms=5, markeredgecolor="white", label=lab[k])
    ax.set_xlabel("predicted chance of a >30% error"); ax.set_ylabel("observed share with a >30% error")
    ax.set_title("Risk calibration, development years 2008-2017", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9); ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
    fig.tight_layout(); fig.savefig(F / "risk_calibration.png", dpi=160); plt.close(fig)


def risk_coverage():
    r = pd.read_csv(T / "v22" / "verifier_risk_coverage.csv")
    keep = [("Historical only", "historical only"), ("Conformal only (interval width)", "conformal only"),
            ("v2.1-structure hybrid (vetoes + conditional risk)", "v2.1 structure"),
            ("v2.2b hybrid (vetoes + three-class risk)", "v2.2")]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, (k, lab) in enumerate(keep):
        g = r[r.verifier == k]
        ax.plot(100 * g.coverage, g.unreliable_among_accepted_pct, color=S[i], lw=2, label=lab)
        ax.text(101, g.unreliable_among_accepted_pct.iloc[-2], "", fontsize=8)
    ax.set_xlabel("share of predictions accepted (%)"); ax.set_ylabel("unreliable among accepted (%)")
    ax.set_title("Risk-coverage, development years 2008-2017", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(F / "risk_coverage.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    prediction(); coverage(); calibration(); risk_coverage()
    print(sorted(p.name for p in F.glob("*.png")))
