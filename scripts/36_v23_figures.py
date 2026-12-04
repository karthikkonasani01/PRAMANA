"""v2.3 figures (reports/figures/v23/): ROC, precision-recall, calibration, risk-coverage, confusion matrices.
Benchmark = 2018-2022, previously seen. Palette: validated categorical slots 1-3."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T, F = ROOT / "reports" / "tables", ROOT / "reports" / "figures" / "v23"
S = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
METHODS = [("V0 v2.2 (recorded)", "v2.2"), ("v2.3 (frozen engine)", "v2.3"), ("V2", "conformal only")]


def load():
    R = pd.read_csv(T / "v23_regression" / "cases_model_predictions.csv.gz")
    R["y"] = (R["ape"] > 0.3).astype(int)
    R["score"] = np.where(R["veto"].astype(str).isin(["True", "1"]), 1.0, R["risk"])
    return R


def roc_pr(R):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for i, (c, lab) in enumerate(METHODS):
        g = R[R.candidate == c]
        fpr, tpr, _ = roc_curve(g.y, g.score)
        p, r, _ = precision_recall_curve(g.y, g.score)
        axes[0].plot(fpr, tpr, color=S[i], lw=2, label=lab)
        axes[1].plot(r, p, color=S[i], lw=2, label=lab)
    axes[0].plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate"); axes[1].set(xlabel="recall", ylabel="precision")
    axes[0].set_title("ROC, 2018-2022 (previously seen)", loc="left", color=INK, fontsize=10)
    axes[1].set_title("Precision-recall, 2018-2022", loc="left", color=INK, fontsize=10)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(F / "roc_pr.png", dpi=160); plt.close(fig)


def calibration(R):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for i, (c, lab) in enumerate(METHODS[:2]):
        g = R[R.candidate == c]
        q = pd.qcut(g["risk"], 10, labels=False, duplicates="drop")
        b = g.groupby(q).agg(pred=("risk", "mean"), obs=("y", "mean"))
        axes[0].plot(b.pred, b.obs, color=S[i], lw=2, marker="o", ms=5, markeredgecolor="white", label=lab)
    axes[0].plot([0, 0.6], [0, 0.6], color=INK2, lw=1, ls="--")
    axes[0].set(xlabel="predicted chance of a >30% error", ylabel="observed share", xlim=(0, 0.6), ylim=(0, 0.6))
    axes[0].set_title("Calibration, 2018-2022 (previously seen)", loc="left", color=INK, fontsize=10)
    axes[0].legend(frameon=False, fontsize=9)
    C = pd.read_csv(T / "v23" / "cand_cases.csv.gz")
    C = C[(C.candidate.isin(["V0", "V3"])) & (C.condition == "C1 as recorded")]
    C["y"] = (C["ape"] > 0.3).astype(int)
    for i, (c, lab) in enumerate((("V0", "v2.2 (refitted per fold)"), ("V3", "v2.3 (V3, Platt)"))):
        g = C[C.candidate == c]
        q = pd.qcut(g["risk"], 10, labels=False, duplicates="drop")
        b = g.groupby(q).agg(pred=("risk", "mean"), obs=("y", "mean"))
        axes[1].plot(b.pred, b.obs, color=S[i], lw=2, marker="o", ms=5, markeredgecolor="white", label=lab)
    axes[1].plot([0, 0.8], [0, 0.8], color=INK2, lw=1, ls="--")
    axes[1].set(xlabel="predicted chance of a >30% error", ylabel="observed share", xlim=(0, 0.8), ylim=(0, 0.8))
    axes[1].set_title("Calibration, development 2008-2017", loc="left", color=INK, fontsize=10)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(F / "calibration.png", dpi=160); plt.close(fig)


def risk_coverage(R):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, (c, lab) in enumerate(METHODS):
        g = R[R.candidate == c].sort_values("score", kind="stable")
        y = g.y.to_numpy()
        k = np.arange(1, len(y) + 1)
        ax.plot(100 * k / len(y), 100 * np.cumsum(y) / k, color=S[i], lw=2, label=lab)
    for i, (c, lab) in enumerate(METHODS[:2]):
        g = R[R.candidate == c]
        acc = g.decision == "ACCEPT"
        ax.scatter([100 * acc.mean()], [100 * g.y[acc].mean()], color=S[i], s=40, zorder=3, edgecolor="white")
        ax.annotate(f"{lab} operating point", (100 * acc.mean(), 100 * g.y[acc].mean()), xytext=(-150, 18 + 14 * i),
                    textcoords="offset points", fontsize=9, color=INK, arrowprops={"arrowstyle": "-", "color": INK2})
    ax.set(xlabel="share of predictions accepted (%)", ylabel="unreliable among accepted (%)", ylim=(0, 10))
    ax.set_title("Risk-coverage, 2018-2022 (previously seen)", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(F / "risk_coverage.png", dpi=160); plt.close(fig)


def confusion(R):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for ax, (c, lab) in zip(axes, METHODS[:2]):
        g = R[R.candidate == c]
        lab_ = np.where(g.ape <= 0.15, "reliable", np.where(g.ape > 0.3, "unreliable", "borderline"))
        m = pd.crosstab(pd.Categorical(lab_, ["reliable", "borderline", "unreliable"]),
                        pd.Categorical(g.decision, ["ACCEPT", "REVIEW", "FLAG"]), dropna=False)
        ax.imshow(m.to_numpy() / m.to_numpy().sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(m.to_numpy()):
            frac = v / m.to_numpy()[i].sum()
            ax.text(j, i, f"{v}", ha="center", va="center", color="white" if frac > 0.55 else INK, fontsize=10)
        ax.set_xticks(range(3), m.columns); ax.set_yticks(range(3), m.index); ax.grid(False)
        ax.set_title(f"{lab}: label x decision (counts)", loc="left", color=INK, fontsize=10)
    fig.tight_layout(); fig.savefig(F / "confusion_matrices.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    R = load()
    roc_pr(R); calibration(R); risk_coverage(R); confusion(R)
    print(sorted(p.name for p in F.glob("*.png")))
