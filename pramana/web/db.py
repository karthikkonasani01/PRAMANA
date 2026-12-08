"""Database layer.

Three tables:
  records    official state x crop x season x year yields with the history features the model reads
  districts  district records used by the Historical agent
  checks     every verification made through the application

The default database is a SQLite file (data/pramana.db). Set DATABASE_URL to use PostgreSQL instead,
for example a free Neon or Supabase database, so that saved checks survive restarts of a hosted app.
Reference tables are loaded from data/app/*.csv.gz the first time the application starts.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import (Column, DateTime, Float, Integer, MetaData, String, Table, Text, create_engine, func,
                        inspect, select, text)

from pramana import config as C

APP_DATA = C.ROOT / "data" / "app"
DEFAULT_URL = f"sqlite:///{C.ROOT / 'data' / 'pramana.db'}"
KEYS = ["state", "crop", "season", "year"]

metadata = MetaData()
checks = Table(
    "checks", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("state", String(64), nullable=False),
    Column("crop", String(32), nullable=False),
    Column("season", String(32), nullable=False),
    Column("year", Integer, nullable=False),
    Column("mode", String(16), nullable=False),            # prediction | submitted
    Column("submitted_yield", Float),
    Column("decision", String(8), nullable=False),
    Column("reason", String(200)),
    Column("predicted_yield", Float),
    Column("official_yield", Float),
    Column("result_json", Text, nullable=False),
)


def _iso(dt) -> str | None:
    """Timestamps are stored in UTC; SQLite drops the zone, so restore it before sending to the browser."""
    if dt is None:
        return None
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat(timespec="seconds")


def database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip() or DEFAULT_URL
    if url.startswith("postgres://"):                      # Heroku/Render style URLs
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


class Database:
    def __init__(self, url: str | None = None):
        self.url = url or database_url()
        # prepare_threshold=None: no server-side prepared statements, so pooled connection strings
        # (PgBouncer, e.g. Neon "-pooler" hosts) work as well as direct ones.
        args = {"prepare_threshold": None} if self.url.startswith("postgresql") else {}
        self.engine = create_engine(self.url, pool_pre_ping=True, pool_recycle=300, connect_args=args, future=True)
        self.kind = self.engine.dialect.name                # sqlite | postgresql

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        """Create tables and load the reference data if it is missing or out of date."""
        metadata.create_all(self.engine)
        for name in ("records", "districts"):
            src = pd.read_csv(APP_DATA / f"{name}.csv.gz", low_memory=False)
            if self.count(name) != len(src):
                with self.engine.begin() as con:
                    con.execute(text(f"DROP TABLE IF EXISTS {name}"))
                rows_per_batch = max(100, 60000 // max(1, len(src.columns)))   # PostgreSQL allows 65,535 values per insert
                src.to_sql(name, self.engine, index=False, chunksize=rows_per_batch,
                           method="multi" if self.kind == "postgresql" else None)
                if name == "records":
                    with self.engine.begin() as con:
                        con.execute(text("CREATE INDEX IF NOT EXISTS ix_records_key ON records (state, crop, season, year)"))

    def count(self, table: str) -> int:
        if not inspect(self.engine).has_table(table):
            return 0
        with self.engine.connect() as con:
            return int(con.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar())

    # ------------------------------------------------------------------ reference data
    def table(self, name: str) -> pd.DataFrame:
        with self.engine.connect() as con:
            return pd.read_sql(text(f"SELECT * FROM {name}"), con)

    def record(self, state: str, crop: str, season: str, year: int) -> pd.DataFrame:
        q = text("SELECT * FROM records WHERE state = :s AND crop = :c AND season = :se AND year = :y")
        with self.engine.connect() as con:
            return pd.read_sql(q, con, params={"s": state, "c": crop, "se": season, "y": int(year)})

    def series(self, state: str, crop: str, season: str) -> list[dict]:
        q = text("SELECT year, yield_t_ha, area_ha, production_t, source, period FROM records "
                 "WHERE state = :s AND crop = :c AND season = :se ORDER BY year")
        with self.engine.connect() as con:
            rows = con.execute(q, {"s": state, "c": crop, "se": season}).mappings().all()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ saved checks
    def save_check(self, result: dict) -> tuple[int, str]:
        now = datetime.now(timezone.utc)
        r = result["record"]
        row = {"created_at": now, "state": r["state"], "crop": r["crop"], "season": r["season"], "year": r["year"],
               "mode": result["mode"], "submitted_yield": result.get("submitted_yield"),
               "decision": result["decision"], "reason": result["reason"][:200],
               "predicted_yield": result["prediction"]["yield"], "official_yield": r.get("official_yield"),
               "result_json": json.dumps(result)}
        with self.engine.begin() as con:
            cid = con.execute(checks.insert().values(**row)).inserted_primary_key[0]
        return int(cid), now.isoformat(timespec="seconds")

    def recent_checks(self, limit: int = 20) -> list[dict]:
        cols = [checks.c[k] for k in ("id", "created_at", "state", "crop", "season", "year", "mode",
                                      "submitted_yield", "decision", "predicted_yield", "official_yield")]
        q = select(*cols).order_by(checks.c.id.desc()).limit(limit)
        with self.engine.connect() as con:
            rows = con.execute(q).mappings().all()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = _iso(d["created_at"])
            out.append(d)
        return out

    def get_check(self, cid: int) -> dict | None:
        with self.engine.connect() as con:
            row = con.execute(select(checks.c.result_json, checks.c.created_at).where(checks.c.id == cid)).first()
        if row is None:
            return None
        out = json.loads(row[0])
        out["check_id"], out["created_at"] = cid, _iso(row[1])
        return out

    def stats(self) -> dict:
        with self.engine.connect() as con:
            n_checks = con.execute(select(func.count()).select_from(checks)).scalar()
        return {"engine": self.kind, "records": self.count("records"), "districts": self.count("districts"),
                "checks": int(n_checks)}
