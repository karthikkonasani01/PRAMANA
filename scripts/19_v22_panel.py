"""v2.2 stage 19 - build the development panel 1997-2017 (data/processed/panel_v22_dev_1997_2017.csv.gz).
See pramana/data/panel.py. 2018-2022 are built only inside scripts/26_v22_final_test.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pramana import config as C  # noqa: E402
from pramana.data.panel import build_panel  # noqa: E402

if __name__ == "__main__":
    P = build_panel(2017)
    P.to_csv(C.ROOT / "data" / "processed" / "panel_v22_dev_1997_2017.csv.gz", index=False)
    print(P.shape, "years", P.year.min(), "-", P.year.max(), "rain missing", int(P.rain_missing.sum()))
