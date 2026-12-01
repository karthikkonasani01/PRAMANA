"""District-level view of the official crop statistics (data.gov.in APY).

PRAMANA works with state records, and every state record is a sum over districts. Looking inside that
sum answers the questions a farmer or a district agriculture officer would ask about a surprising number:

  * Did the usual districts report this year, or is a big growing district missing?  (coverage)
  * Did one district report an impossible yield (a unit or typing error)?             (district outliers)
  * Did most districts move together (a real season event, e.g. a drought) or not?    (agreement)
  * Is the state figure different only because the mix of districts changed?          (composition)

`record_quality()` computes these for every state record, using the record's own year and the years
before it. `bottom_up_expectation()` predicts a state yield from district histories, using only years
before the case year (no peeking).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pramana import config as C
from pramana.data.integrate import CROP_MAP

KEY = ["state", "crop", "season"]


def load_district() -> pd.DataFrame:
    """District x crop x season x year with area, production and yield, same filters as the state build."""
    crops = C.crop_config()["crops"]
    d = pd.read_csv(C.APY_DISTRICT)
    for col in ["State_Name", "District_Name", "Season", "Crop"]:
        d[col] = d[col].astype(str).str.strip()
    d = d[d["Crop"].isin(CROP_MAP)].copy()
    d["crop"] = d["Crop"].map(CROP_MAP)
    d = d.dropna(subset=["Production"])
    d = d[(d["Area"] > 0) & (d["Crop_Year"] <= 2014)]
    d = d.rename(columns={"State_Name": "state", "District_Name": "district", "Season": "season",
                          "Crop_Year": "year", "Area": "area_ha", "Production": "production_t"})
    d = (d.groupby(KEY + ["district", "year"], as_index=False)[["area_ha", "production_t"]].sum())
    d["yield_t_ha"] = d["production_t"] / d["area_ha"]
    d["ceiling"] = d["crop"].map(lambda c: crops[c]["yield_ceiling_t_ha"])
    d["plausible_min"] = d["crop"].map(lambda c: crops[c]["plausible_min_t_ha"])
    return d


def record_quality(dist: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """One row per state record with district-based quality indicators (uses years <= the record's year)."""
    rows = []
    for (st, cr, se), g in dist.groupby(KEY):
        g = g.sort_values("year")
        piv_area = g.pivot_table(index="year", columns="district", values="area_ha", aggfunc="sum")
        piv_y = g.pivot_table(index="year", columns="district", values="yield_t_ha", aggfunc="mean")
        years = piv_area.index.to_numpy()
        for i, y in enumerate(years):
            prev = piv_area.loc[[v for v in years if y - lookback <= v < y]]
            a_now, y_now = piv_area.loc[y], piv_y.loc[y]
            present = a_now.dropna().index
            row = {"state": st, "crop": cr, "season": se, "year": int(y), "n_districts": len(present),
                   "area_ha": float(a_now.sum())}
            # district outliers: impossible for the crop, or > 4x / < 0.2x the district's own past median
            ceil, pmin = g["ceiling"].iloc[0], g["plausible_min"].iloc[0]
            past_y = piv_y.loc[[v for v in years if v < y]]
            med = past_y.median()
            ratio = (y_now / med).reindex(present)
            hi_out = [(d, float(y_now[d]), float(a_now[d])) for d in present
                      if y_now[d] > ceil or (pd.notna(ratio.get(d)) and ratio[d] > 4)]
            lo_out = [(d, float(y_now[d]), float(a_now[d])) for d in present
                      if y_now[d] < pmin or (pd.notna(ratio.get(d)) and ratio[d] < 0.2)]
            for name, out in (("high", hi_out), ("low", lo_out)):
                row[f"{name}_outlier_districts"] = "; ".join(f"{d.title()} {v:.2f} t/ha" for d, v, _ in out[:4])
                row[f"{name}_outlier_share"] = sum(a for _, _, a in out) / row["area_ha"] if row["area_ha"] else 0.0
            # uniform: several districts report the same yield to the second decimal - one factor applied to all
            yv = y_now.reindex(present).dropna()
            if len(yv) >= 3:
                medv = float(np.median(yv))
                same_all = (yv - medv).abs() / medv < 0.002
                row["uniform_share"] = float(a_now.reindex(yv.index)[same_all].sum() / row["area_ha"]) if same_all.sum() >= 3 else 0.0
            else:
                row["uniform_share"] = 0.0
            # carried forward: the district reports (almost) exactly last year's yield - an estimate, not a harvest
            if i > 0:
                y_prev = piv_y.loc[years[i - 1]].reindex(present)
                same = ((y_now.reindex(present) - y_prev).abs() / y_prev < 0.002).fillna(False)
                row["carried_forward_share"] = float(a_now.reindex(present)[same].sum() / row["area_ha"])
            else:
                row["carried_forward_share"] = 0.0
            if len(prev):
                usual = prev.mean()                                   # usual area per district
                usual = usual[usual > 0]
                share = usual / usual.sum()
                missing = share.index.difference(present)
                row["missing_usual_share"] = float(share.reindex(missing).sum())
                row["missing_districts"] = "; ".join(d.title() for d in share.reindex(missing).sort_values(ascending=False).index[:3]
                                                     if share[d] >= 0.03)
                row["area_vs_usual"] = row["area_ha"] / float(prev.sum(axis=1).median())
                # composition: this year's district yields, weighted by the usual area shares
                common = share.index.intersection(present)
                if len(common) and share.reindex(common).sum() > 0.5:
                    w = share.reindex(common) / share.reindex(common).sum()
                    row["fixed_share_yield"] = float((w * y_now.reindex(common)).sum())
                # agreement: how many districts moved the same way as their own recent level
                ref = past_y.tail(3).mean().reindex(present)
                ch = (y_now.reindex(present) / ref).dropna()
                if len(ch) >= 3:
                    wts = a_now.reindex(ch.index)
                    row["district_median_change"] = float(np.median(ch) - 1)
                    row["share_districts_down"] = float((wts * (ch < 0.95)).sum() / wts.sum())
                    row["share_districts_up"] = float((wts * (ch > 1.05)).sum() / wts.sum())
            rows.append(row)
    q = pd.DataFrame(rows)
    return q


def diagnose(row: pd.Series, state_yield: float) -> tuple[str, str]:
    """Plain-language reading of one state record: (category, explanation)."""
    msgs = []
    if row.get("uniform_share", 0) >= 0.5:
        msgs.append(f"districts covering {100 * row['uniform_share']:.0f}% of the area all report the same yield (one factor applied, not measured)")
    if row.get("carried_forward_share", 0) >= 0.5:
        msgs.append(f"{100 * row['carried_forward_share']:.0f}% of the area repeats last year's yield exactly (an estimate, not a harvest)")
    down = row.get("share_districts_down", np.nan)
    if row.get("high_outlier_share", 0) >= 0.02 and row.get("high_outlier_districts"):
        msgs.append(f"district figures far above what the crop or the district normally yields ({row['high_outlier_districts']})")
    # very low district yields are crop failures when the season hit most districts; otherwise likely errors
    if row.get("low_outlier_share", 0) >= 0.02 and row.get("low_outlier_districts") and not (pd.notna(down) and down >= 0.5):
        msgs.append(f"district figures are implausibly low while other districts were normal ({row['low_outlier_districts']})")
    if row.get("missing_usual_share", 0) >= 0.25:
        names = row.get("missing_districts") or "several districts"
        msgs.append(f"{100 * row['missing_usual_share']:.0f}% of the usual growing area did not report ({names})")
    av = row.get("area_vs_usual", np.nan)
    if pd.notna(av) and (av < 0.3 or av > 3):
        msgs.append(f"reported area is {av:.1f}x the usual (reports missing or duplicated)")
    fs = row.get("fixed_share_yield", np.nan)
    if pd.notna(fs) and fs > 0 and abs(np.log(state_yield / fs)) > np.log(1.2):
        msgs.append(f"with the usual mix of districts the state yield would be {fs:.2f} t/ha, not {state_yield:.2f}")
    if msgs:
        return "record problem", "; ".join(msgs)
    up = row.get("share_districts_up", np.nan)
    medc = row.get("district_median_change", np.nan)
    if pd.notna(down) and down >= 0.7 and medc <= -0.15:
        return "real season event", f"{100 * down:.0f}% of the area fell (median district {100 * medc:+.0f}%)"
    if pd.notna(up) and up >= 0.7 and medc >= 0.15:
        return "real season event", f"{100 * up:.0f}% of the area rose (median district {100 * medc:+.0f}%)"
    return "consistent record", "districts look ordinary; the difference is the model's"


def bottom_up_expectation(dist: pd.DataFrame, state: str, crop: str, season: str, year: int,
                          last_year: int, min_years: int = 5):
    """Expected state yield from district histories (years <= last_year < year): each district's own
    robust level (median of its last 5 years, scaled by its long trend), weighted by the area shares
    of the most recent available year. Returns (expected, n_districts, area_share_covered) or None."""
    g = dist[(dist.state == state) & (dist.crop == crop) & (dist.season == season)]
    return bottom_up_from_group(g, year, last_year, min_years)


def bottom_up_from_group(g: pd.DataFrame, year: int, last_year: int, min_years: int = 5):
    """Same as bottom_up_expectation for one state-crop-season's district rows."""
    g = g[g.year <= min(last_year, year - 1)]
    if g.empty:
        return None
    last = g.year.max()
    shares = g[g.year == last].set_index("district")["area_ha"]
    shares = shares / shares.sum()
    num = cov = 0.0
    n = 0
    for dname, s in shares.items():
        h = g[g.district == dname].sort_values("year")
        h = h[(h.yield_t_ha > h.plausible_min) & (h.yield_t_ha < h.ceiling)]
        if len(h) < min_years:
            continue
        ly = np.log(h.yield_t_ha.to_numpy())
        yrs = h.year.to_numpy()
        slope = np.polyfit(yrs, ly, 1)[0] if len(h) >= 8 else 0.0
        slope = float(np.clip(slope, -0.03, 0.05))
        recent = h.tail(5)
        level = np.median(np.log(recent.yield_t_ha)) + slope * (year - np.median(recent.year))
        num += s * np.exp(level)
        cov += s
        n += 1
    if n == 0 or cov < 0.6:
        return None
    return num / cov, n, cov


def attach_quality(state_df: pd.DataFrame, dist: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add `record_issue` (plain text, empty if none), `record_category` and `record_trusted` to state records."""
    dist = load_district() if dist is None else dist
    q = record_quality(dist)
    m = state_df.merge(q.drop(columns=["n_districts", "area_ha"]), on=KEY + ["year"], how="left")
    cats = [diagnose(r, r.yield_t_ha) for _, r in m.iterrows()]
    m["record_category"] = [c for c, _ in cats]
    m["record_issue"] = [w if c == "record problem" else "" for c, w in cats]
    m["record_trusted"] = m["record_category"] != "record problem"
    return m
