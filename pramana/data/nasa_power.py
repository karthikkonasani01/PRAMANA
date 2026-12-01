"""NASA POWER monthly weather -> crop-season aggregates per state.

These are the exact definitions used to build data/raw/nasa_power/nasa_power_state_season_1995_2015.csv
(checked against the live API: the rebuilt file matches the shipped one). The download itself is in
scripts/fetch_nasa_power.py.

Source  NASA POWER monthly point API, community AG
        https://power.larc.nasa.gov/api/temporal/monthly/point
        T2M, T2M_MAX, T2M_MIN (deg C; monthly T2M_MAX / T2M_MIN are the month's extremes), RH2M (%),
        PRECTOTCORR (mm/day), ALLSKY_SFC_SW_DWN (MJ/m2/day), GWETROOT (root-zone soil wetness, 0-1)

Season windows for crop year Y
  KH  Jun-Sep Y           monsoon (Kharif, Autumn, winter rice)
  RB  Oct Y - Mar Y+1     winter (Rabi);  TMAX_FM over Feb-Mar Y+1 (grain filling),  TMIN_DJF over Dec Y - Feb Y+1
  SM  Mar-May Y           summer
  AN  Jan-Dec Y           whole year

Aggregation: temperatures, humidity, radiation and soil wetness are means of the monthly values; TMAX is the
mean of the monthly maxima; TMIN_DJF is the lowest monthly minimum; precipitation is the sum of
(mm/day x days in month). A state's value is the mean over its sampling points (pramana/data/sampling_points.py).
"""
from __future__ import annotations

import calendar
from decimal import ROUND_HALF_UP, Decimal

API = "https://power.larc.nasa.gov/api/temporal/monthly/point"
PARAMETERS = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "ALLSKY_SFC_SW_DWN", "GWETROOT"]
FIRST_YEAR, LAST_YEAR = 1995, 2015          # rows in the file; Rabi of LAST_YEAR needs Jan-Mar of LAST_YEAR + 1

# output column -> decimals written to the CSV
COLUMNS = [("KH_T2M", 2), ("KH_TMAX", 2), ("KH_RH", 1), ("KH_PREC", 1), ("KH_SRAD", 2), ("KH_GWR", 3),
           ("RB_T2M", 2), ("RB_TMAX_FM", 2), ("RB_TMIN_DJF", 2), ("RB_RH", 1), ("RB_PREC", 1), ("RB_SRAD", 2),
           ("RB_GWR", 3), ("SM_T2M", 2), ("SM_TMAX", 2), ("SM_PREC", 1), ("AN_T2M", 2), ("AN_RH", 1),
           ("AN_PREC", 1), ("AN_GWR", 3)]
MISSING = -999.0


def request_url(lat: float, lon: float, start: int = FIRST_YEAR, end: int = LAST_YEAR + 1) -> str:
    return (f"{API}?parameters={','.join(PARAMETERS)}&community=AG&longitude={lon}&latitude={lat}"
            f"&start={start}&end={end}&format=JSON")


def season_values(p: dict, Y: int) -> dict:
    """`p` is properties.parameter of one API response; returns the unrounded season values for year Y."""
    def v(par, y, m):
        x = p[par][f"{y}{m:02d}"]
        if x is None or x <= MISSING:
            raise ValueError(f"missing NASA POWER value {par} {y}-{m:02d}")
        return x

    KH = [(Y, m) for m in (6, 7, 8, 9)]
    RB = [(Y, 10), (Y, 11), (Y, 12), (Y + 1, 1), (Y + 1, 2), (Y + 1, 3)]
    FM = [(Y + 1, 2), (Y + 1, 3)]
    DJF = [(Y, 12), (Y + 1, 1), (Y + 1, 2)]
    SM = [(Y, 3), (Y, 4), (Y, 5)]
    AN = [(Y, m) for m in range(1, 13)]

    def mean(par, L):
        return sum(v(par, y, m) for y, m in L) / len(L)

    def total(par, L):          # mm/day -> mm
        return sum(v(par, y, m) * calendar.monthrange(y, m)[1] for y, m in L)

    return {
        "KH_T2M": mean("T2M", KH), "KH_TMAX": mean("T2M_MAX", KH), "KH_RH": mean("RH2M", KH),
        "KH_PREC": total("PRECTOTCORR", KH), "KH_SRAD": mean("ALLSKY_SFC_SW_DWN", KH), "KH_GWR": mean("GWETROOT", KH),
        "RB_T2M": mean("T2M", RB), "RB_TMAX_FM": mean("T2M_MAX", FM),
        "RB_TMIN_DJF": min(v("T2M_MIN", y, m) for y, m in DJF), "RB_RH": mean("RH2M", RB),
        "RB_PREC": total("PRECTOTCORR", RB), "RB_SRAD": mean("ALLSKY_SFC_SW_DWN", RB), "RB_GWR": mean("GWETROOT", RB),
        "SM_T2M": mean("T2M", SM), "SM_TMAX": mean("T2M_MAX", SM), "SM_PREC": total("PRECTOTCORR", SM),
        "AN_T2M": mean("T2M", AN), "AN_RH": mean("RH2M", AN), "AN_PREC": total("PRECTOTCORR", AN),
        "AN_GWR": mean("GWETROOT", AN),
    }


def state_values(point_params: list[dict], Y: int) -> dict:
    per = [season_values(p, Y) for p in point_params]
    return {k: sum(r[k] for r in per) / len(per) for k, _ in COLUMNS}


def fixed(x: float, decimals: int) -> str:
    """Round half away from zero on the exact binary value (same as JavaScript's toFixed, used for the shipped file)."""
    return str(Decimal(x).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def csv_header() -> str:
    return "state,year," + ",".join(c for c, _ in COLUMNS)


def csv_row(state: str, year: int, values: dict) -> str:
    return f'"{state}",{year},' + ",".join(fixed(values[c], d) for c, d in COLUMNS)
