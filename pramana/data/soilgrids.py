"""ISRIC SoilGrids 2.0 -> topsoil (0-30 cm) properties per sampling point.

These are the exact definitions used to build data/raw/soilgrids/soilgrids_points_0_30cm.csv (checked against
the live API). The download itself is in scripts/fetch_soilgrids.py.

Source  https://rest.isric.org/soilgrids/v2.0/properties/query  (mean prediction, 250 m)
Value   thickness-weighted mean of the 0-5, 5-15 and 15-30 cm layers, divided by the layer's d_factor:
        phh2o  pH (water)          soc  soil organic carbon, g/kg (divide by 10 for %)
        nitrogen  total N, g/kg    clay, sand  %          cec  cation exchange capacity, cmol(+)/kg
"""
from __future__ import annotations

from pramana.data.nasa_power import fixed

API = "https://rest.isric.org/soilgrids/v2.0/properties/query"
PROPERTIES = ["phh2o", "soc", "nitrogen", "clay", "sand", "cec"]
DEPTHS = ["0-5cm", "5-15cm", "15-30cm"]
DECIMALS = {"phh2o": 3, "soc": 3, "nitrogen": 4, "clay": 2, "sand": 2, "cec": 2}
OFFSETS = [(0.15, 0.15), (0.15, -0.15), (-0.15, 0.15), (-0.15, -0.15)]


def request_url(lat: float, lon: float) -> str:
    q = "&".join([f"lon={lon}", f"lat={lat}"] + [f"property={p}" for p in PROPERTIES]
                 + [f"depth={d}" for d in DEPTHS] + ["value=mean"])
    return f"{API}?{q}"


def aggregate(response: dict) -> dict | None:
    """Thickness-weighted 0-30 cm mean per property; None when the location has no soil data (city, water)."""
    out = {}
    for layer in response["properties"]["layers"]:
        d = layer["unit_measure"]["d_factor"]
        s = w = 0.0
        for depth in layer["depths"]:
            t = depth["range"]["bottom_depth"] - depth["range"]["top_depth"]
            v = depth["values"]["mean"]
            if v is not None:
                s += t * v / d
                w += t
        out[layer["name"]] = s / w if w else None
    if all(out.get(p) is None for p in PROPERTIES):
        return None
    return out


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def csv_header() -> str:
    return "state,lat0,lon0,lat,lon," + ",".join(PROPERTIES)


def csv_row(state: str, lat0: float, lon0: float, lat: float, lon: float, values: dict) -> str:
    props = ",".join("" if values.get(p) is None else fixed(values[p], DECIMALS[p]) for p in PROPERTIES)
    return f'"{state}",{_num(lat0)},{_num(lon0)},{_num(lat)},{_num(lon)},{props}'
