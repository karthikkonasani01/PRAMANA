"""Stage 1 - reproduce the base paper (Hoque et al., IEEE Access 2024) and stress-test its protocol.

Outputs
  reports/tables/stage1_*.csv          all numbers
  reports/figures/stage1_*.png         figures for the report / review slides
  reports/STAGE1_REPRODUCTION.md       auto-written summary

Run:  python scripts/01_reproduce_base_paper.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

from pramana.config import REPORTS, TABLES, FIGURES  # noqa: E402
from pramana.data.base_dataset import load_base_india, describe_differences, TARGET  # noqa: E402
from pramana.models import baseline_paper as bp  # noqa: E402
from pramana.evaluation import plotstyle as ps  # noqa: E402


def main():
    ps.apply()
    import matplotlib.pyplot as plt

    df, log = load_base_india()
    diffs = describe_differences(df)
    print("Cleaning log:", log)

    # ---- Paper protocol: random 80/20 -------------------------------------------------
    train, test = bp.split_paper(df)
    t3 = bp.fit_eval(bp.make_models("default"), train, test)
    t5 = bp.fit_eval(bp.make_models("tuned"), train, test)
    twin = bp.twin_rate(train, test)
    t3.to_csv(TABLES / "stage1_table3_default_random_split.csv", index=False)
    t5.to_csv(TABLES / "stage1_table5_tuned_random_split.csv", index=False)

    # stability of the paper protocol over 10 random seeds (tuned YGBR)
    seeds = []
    for s in range(10):
        tr, te = bp.split_paper(df, seed=s)
        r = bp.fit_eval({"YGBR": bp.make_models("tuned")["YGBR"]}, tr, te, include_naive=False).iloc[0]
        seeds.append({"seed": s, "test_R2_pct": r["test_R2_pct"], "test_MAE_t_ha": r["test_MAE_t_ha"], "twin_rate": bp.twin_rate(tr, te)})
    seeds = pd.DataFrame(seeds)
    seeds.to_csv(TABLES / "stage1_random_split_seeds.csv", index=False)

    # ---- Table 4: K-fold sweep --------------------------------------------------------
    t4 = bp.kfold_table(df)
    t4.to_csv(TABLES / "stage1_table4_kfold.csv", index=False)

    # ---- GridSearchCV under both CV schemes -------------------------------------------
    gs = pd.concat([bp.grid_search(df, "kfold"), bp.grid_search(df, "group")], ignore_index=True)
    gs.to_csv(TABLES / "stage1_gridsearch.csv", index=False)

    # ---- Leakage-aware protocols ------------------------------------------------------
    grp = bp.group_cv_eval(bp.make_models("tuned"), df)
    grp.to_csv(TABLES / "stage1_groupkfold_crop_year.csv", index=False)
    percrop = bp.group_cv_per_crop(bp.make_models("tuned")["YGBR"], df)
    percrop.to_csv(TABLES / "stage1_groupkfold_per_crop_ygbr.csv", index=False)
    tr_t, te_t = bp.split_temporal(df, 2009)
    tmp = bp.fit_eval(bp.make_models("tuned"), tr_t, te_t)
    tmp.to_csv(TABLES / "stage1_temporal_2009_2013.csv", index=False)

    # ---- Summary table across protocols ---------------------------------------------
    def pick(t, model):
        r = t[t.model == model].iloc[0]
        return {k: r[f"test_{k}"] for k in ["R2_pct", "MAPE_pct", "P95_APE_pct", "max_APE_pct", "MAE_t_ha", "RMSE_t_ha", "within_crop_R2_pct"]}

    summary = []
    for proto, table in [("Paper: random 80/20", t5), ("GroupKFold (crop-year)", grp), ("Temporal (test 2009-13)", tmp)]:
        for model in ["YGBR", "YK-NN", "YMLR (linear)", "Crop-mean (no weather)"]:
            summary.append({"protocol": proto, "model": model, **pick(table, model)})
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES / "stage1_protocol_summary.csv", index=False)

    # ---- Figures ----------------------------------------------------------------------
    protos = summary.protocol.unique().tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, metric, title in [(axes[0], "R2_pct", "R² on held-out data (%)"), (axes[1], "MAPE_pct", "Mean absolute % error (lower is better)")]:
        x = np.arange(len(protos))
        w = 0.32
        for i, (model, color) in enumerate([("YGBR", ps.BLUE), ("Crop-mean (no weather)", ps.ORANGE)]):
            vals = [summary[(summary.protocol == p) & (summary.model == model)][metric].iloc[0] for p in protos]
            ax.bar(x + (i - 0.5) * w, vals, width=w * 0.9, color=color, label=model)
            for xi, v in zip(x + (i - 0.5) * w, vals):
                ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=ps.INK)
        ax.set_xticks(x, [p.replace(" (", "\n(") for p in protos], fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, 112)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Stage 1 - base paper reproduced, then re-tested without crop-year leakage", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES / "stage1_protocols.png")
    plt.close(fig)

    # predicted vs actual, random vs temporal
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True, sharey=True)
    for ax, (tr_, te_), title in [
        (axes[0], (train, test), "Paper protocol (random 80/20)"),
        (axes[1], (tr_t, te_t), "Temporal hold-out (2009-2013)"),
    ]:
        m = bp.make_models("tuned")["YGBR"]
        m.fit(tr_[bp.NUMERIC + bp.CATEGORICAL], tr_[TARGET])
        p = m.predict(te_[bp.NUMERIC + bp.CATEGORICAL]) / 1e4
        a = te_[TARGET].to_numpy() / 1e4
        ax.scatter(a, p, s=14, color=ps.BLUE, alpha=0.55, edgecolors="white", linewidths=0.4)
        lim = [0.4, 40]
        ax.plot(lim, lim, color=ps.INK2, linewidth=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ticks = [0.5, 1, 2, 5, 10, 20]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        r2 = 100 * (1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2))
        mape = 100 * np.mean(np.abs(p - a) / a)
        ax.set_title(f"{title}\nR² {r2:.2f}%  ·  MAPE {mape:.1f}%", fontsize=10.5)
        ax.set_xlabel("Actual yield (t/ha, log)")
    axes[0].set_ylabel("Predicted yield (t/ha, log)")
    fig.tight_layout()
    fig.savefig(FIGURES / "stage1_pred_vs_actual.png")
    plt.close(fig)

    # ---- Write summary markdown ------------------------------------------------------
    g_def = t3.set_index("model"); g_tun = t5.set_index("model")
    lines = []
    lines.append("# Stage 1 - Base paper reproduction\n")
    lines.append("Auto-generated by `scripts/01_reproduce_base_paper.py`. All numbers come from the CSVs in `reports/tables/`.\n")
    lines.append("## Data preparation (paper Section III-E)\n")
    lines.append("| Step | Paper | Reproduced |\n|---|---|---|")
    lines.append(f"| India rows | 4,048 | {log['india_rows']:,} |")
    lines.append(f"| Duplicates removed | 664 | {log['duplicates_removed']:,} |")
    lines.append(f"| Outliers removed (IQR on yield and pesticides) | 242 | {log['outliers_removed']:,} |")
    lines.append(f"| Final rows | 3,142 | {log['after_outliers']:,} |")
    lines.append(f"| Crops | 6 (stated) | {diffs['n_crops_in_file']} ({', '.join(diffs['crops_in_file'])}) |")
    lines.append(f"| India rainfall | 935.9-1,401.4 mm, varies by year (Table 1) | constant {diffs['rainfall_unique_values'][0]:.0f} mm in the public file |\n")
    lines.append("Temperature, pesticide and yield statistics match the paper's Table 1 to two decimals.\n")
    lines.append("**Encoding note.** The paper says the model has n = 10 inputs. With 8 crops that means dropping one "
                 "dummy (3 numeric + 7). But with a dropped dummy the *default* GBR cannot isolate the reference crop "
                 "(Cassava) and scores only ~85% R², far from the paper's 99.13%. Full one-hot (3 + 8 = 11 inputs) "
                 "reproduces the paper's reported scores, so this reproduction uses it.\n")
    lines.append("## Paper protocol (random 80/20 split)\n")
    lines.append("| Model | Paper test R² (default -> tuned) | Reproduced test R² (default -> tuned) | Reproduced test MAE t/ha (tuned) |\n|---|---|---|---|")
    paper = {"YMLR (linear)": ("96.76", "96.13"), "YK-NN": ("99.11", "98.29"), "YGBR": ("99.13", "99.98")}
    for mname, (pd_, pt_) in paper.items():
        lines.append(f"| {mname} | {pd_} -> {pt_} | {g_def.loc[mname,'test_R2_pct']:.2f} -> {g_tun.loc[mname,'test_R2_pct']:.2f} | {g_tun.loc[mname,'test_MAE_t_ha']:.4f} |")
    lines.append(f"| Crop-mean (no weather at all) | - | {g_tun.loc['Crop-mean (no weather)','test_R2_pct']:.2f} | {g_tun.loc['Crop-mean (no weather)','test_MAE_t_ha']:.4f} |\n")
    lines.append(f"Over 10 random seeds, tuned YGBR test R² = {seeds.test_R2_pct.mean():.3f} ± {seeds.test_R2_pct.std():.3f} %. "
                 f"In the paper split, **{100*twin:.1f}% of test rows have an exact copy (same crop, year and yield) in the training set** "
                 f"(each crop-year yield appears ~{diffs['rows_per_crop_year_median']:.0f} times, once per temperature station).\n")
    lines.append("## Same models, leakage-aware protocols\n")
    lines.append("| Protocol | Model | R² % | MAPE % | 95th-pct error % | Worst single error % | MAE t/ha |\n|---|---|---|---|---|---|---|")
    for _, r in summary.iterrows():
        lines.append(f"| {r.protocol} | {r.model} | {r.R2_pct:.2f} | {r.MAPE_pct:.1f} | {r.P95_APE_pct:.1f} | {r.max_APE_pct:.0f} | {r.MAE_t_ha:.3f} |")
    lines.append("\nWithin-crop R² is in the CSV; it is not shown here because each crop's yield varies only 6-19% "
                 "around its mean, so a few wild predictions push it to large negative values.\n")
    # per-crop error of tuned YGBR under the crop-year GroupKFold protocol
    lines.append("### Tuned YGBR, crop-year GroupKFold: error by crop\n")
    lines.append(percrop.to_markdown(index=False, floatfmt=".1f"))
    lines.append("\n## Grid search\n")
    lines.append(gs.to_markdown(index=False))
    lines.append("\n## Reading the results\n")
    lines.append("* The paper's pipeline and its near-perfect scores are reproducible from the public file.\n"
                 "* Most of the cross-crop R² comes from crop identity: a model that only knows the crop already scores high.\n"
                 "* When copies of the same crop-year cannot sit on both sides of the split, accuracy falls sharply - "
                 "this is the gap between *average accuracy* and *per-prediction reliability* that PRAMANA addresses.\n")
    (REPORTS / "STAGE1_REPRODUCTION.md").write_text("\n".join(lines), encoding="utf-8")

    json.dump({"log": log, "differences": diffs, "twin_rate_paper_split": twin}, open(TABLES / "stage1_facts.json", "w"), indent=2)
    print(summary.round(2).to_string(index=False))
    print("twin rate:", round(twin, 3))
    print(gs.to_string(index=False))


if __name__ == "__main__":
    main()
