"""Central paths and config loading.

Every script imports paths from here, so the project can be moved anywhere and
still run (all paths are relative to the repository root).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CONFIG_DIR = ROOT / "configs"
MODELS_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

# Raw files (see data/raw/SOURCES.md for provenance and checksums)
BASE_YIELD_DF = DATA_RAW / "base_kaggle" / "yield_df.csv"
BASE_PESTICIDES = DATA_RAW / "base_kaggle" / "pesticides.csv"
APY_DISTRICT = DATA_RAW / "district_apy" / "crop_production_district.csv"
IMD_SUBDIV = DATA_RAW / "imd_rainfall" / "subdiv_rainfall_1901_2015.csv"
NASA_POWER = DATA_RAW / "nasa_power" / "nasa_power_state_season_1995_2015.csv"
SOILGRIDS = DATA_RAW / "soilgrids" / "soilgrids_points_0_30cm.csv"
ECOCROP = DATA_RAW / "ecocrop" / "EcoCrop_DB.csv"

# Processed outputs
INTEGRATED = DATA_PROCESSED / "pramana_state_dataset.csv"
REAL_ANOMALIES = DATA_PROCESSED / "apy_implausible_records.csv"

for _d in (DATA_PROCESSED, MODELS_DIR, FIGURES, TABLES):
    _d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict:
    """Load a YAML file from configs/ (cached)."""
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def crop_config() -> dict:
    return load_yaml("crop_requirements.yaml")


def engine_config() -> dict:
    return load_yaml("engine.yaml")


def states_config() -> dict:
    return load_yaml("states.yaml")
