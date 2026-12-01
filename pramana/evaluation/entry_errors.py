"""Unit / data-entry error typology (same rules as scripts/08_build_benchmark.py, category C).

Factors come from unit conventions, not from PRAMANA's thresholds: quintal/ha entered as t/ha (x10),
decimal shift (x0.1), per-acre area (x2.471), per-acre yield (x0.4047), first two significant digits
transposed, and another crop's yield for the same state, season and year. A case is kept only if the
value moves by more than 30%.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TYPES = ["quintal_as_tonne_x10", "decimal_shift_x0.1", "per_acre_area_x2.471", "per_acre_yield_x0.4047",
         "digit_transposition", "wrong_crop"]


def corrupt(r: pd.Series, t: str, by_key: pd.Series, rng: np.random.Generator):
    v = float(r["yield_t_ha"])
    if t == "quintal_as_tonne_x10":
        new = v * 10
    elif t == "decimal_shift_x0.1":
        new = v * 0.1
    elif t == "per_acre_area_x2.471":
        new = v * 2.471
    elif t == "per_acre_yield_x0.4047":
        new = v * 0.4047
    elif t == "digit_transposition":
        digits = [ch for ch in f"{v:.2f}" if ch.isdigit()]
        first = next((q for q, ch in enumerate(digits) if ch != "0"), None)
        if first is None or first + 1 >= len(digits) or digits[first] == digits[first + 1]:
            return None
        digits[first], digits[first + 1] = digits[first + 1], digits[first]
        new = float("".join(digits)) / 100
    else:
        others = [c for (s, se, y, c) in by_key.index if (s, se, y) == (r["state"], r["season"], r["year"]) and c != r["crop"]]
        if not others:
            return None
        new = float(by_key[(r["state"], r["season"], r["year"], others[rng.integers(len(others))])])
    return new if new > 0 and abs(math.log(new / v)) > math.log(1.3) else None
