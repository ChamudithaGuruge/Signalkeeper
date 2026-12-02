"""Data access layer.

csv    -> files in data/ (demo / hackathon)
impala -> CDP tables via impyla (production). SQL lives in sql/hive_queries.sql;
          table/column names there are placeholders to map to the real NOC tables.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .config import ROOT, SETTINGS

TOWER_COLS = ["tower_id", "name", "lat", "lon", "battery_ah", "battery_install_date",
              "load_w", "subscribers", "is_hub", "parent_hub", "critical_site"]
ALARM_COLS = ["event_id", "tower_id", "mains_fail_ts", "site_down_ts", "mains_restore_ts"]
GEN_COLS = ["generator_id", "depot", "lat", "lon", "kva", "status", "fuel_l", "burn_lph"]
SITE_GEN_COLS = ["tower_id", "fuel_l", "burn_lph", "last_reading_ts"]
LIVE_ALARM_COLS = ["tower_id", "alarm", "raised_ts"]


def _read_sql_file() -> dict[str, str]:
    """Parse sql/hive_queries.sql into {name: sql} using '-- name: xxx' markers."""
    text = (ROOT / "sql" / "hive_queries.sql").read_text()
    out, name, buf = {}, None, []
    for line in text.splitlines():
        if line.startswith("-- name:"):
            if name:
                out[name] = "\n".join(buf).strip().rstrip(";")
            name, buf = line.split(":", 1)[1].strip(), []
        elif name:
            buf.append(line)
    if name:
        out[name] = "\n".join(buf).strip().rstrip(";")
    return out


def _impala(query_name: str) -> pd.DataFrame:
    from impala.dbapi import connect  # pip install impyla

    sql = _read_sql_file()[query_name].format(db=SETTINGS.impala_db)
    conn = connect(host=SETTINGS.impala_host, port=SETTINGS.impala_port,
                   auth_mechanism=SETTINGS.impala_auth, use_ssl=True,
                   kerberos_service_name="impala")
    try:
        return pd.read_sql(sql, conn)
    finally:
        conn.close()


def _csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(Path(SETTINGS.data_dir) / name, **kw)


@lru_cache(maxsize=1)
def towers() -> pd.DataFrame:
    df = _impala("towers") if SETTINGS.data_backend == "impala" else _csv("towers.csv")
    df["parent_hub"] = df["parent_hub"].astype(object).where(df["parent_hub"].notna(), None)
    df["is_hub"] = df["is_hub"].astype(bool)
    df["critical_site"] = df["critical_site"].fillna("").astype(str)
    df["battery_install_date"] = pd.to_datetime(df["battery_install_date"], errors="coerce")
    return df[TOWER_COLS]


@lru_cache(maxsize=1)
def alarms() -> pd.DataFrame:
    df = _impala("alarm_events") if SETTINGS.data_backend == "impala" else _csv("alarms.csv")
    for c in ("mains_fail_ts", "site_down_ts", "mains_restore_ts"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df[ALARM_COLS]


@lru_cache(maxsize=1)
def generators() -> pd.DataFrame:
    df = _impala("generators") if SETTINGS.data_backend == "impala" else _csv("generators.csv")
    for c in ("fuel_l", "burn_lph"):              # older files without fuel telemetry -> runtime unknown
        if c not in df:
            df[c] = float("nan")
    return df[GEN_COLS]


@lru_cache(maxsize=1)
def site_gensets() -> pd.DataFrame:
    """Fixed site diesel generators (auto-start on mains failure) with the latest fuel reading."""
    if SETTINGS.data_backend == "impala":
        df = _impala("site_gensets")
    else:
        p = Path(SETTINGS.data_dir) / "site_gensets.csv"
        df = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=SITE_GEN_COLS)
    df["last_reading_ts"] = pd.to_datetime(df["last_reading_ts"], errors="coerce")
    return df[SITE_GEN_COLS]


def live_alarms(source: str | None = None) -> pd.DataFrame:
    """Open MAINS_FAILURE alarms (not cached: re-read on every run). CSV path, or Impala query in production."""
    if source:
        df = pd.read_csv(source)
    elif SETTINGS.data_backend == "impala":
        df = _impala("live_alarms")
    else:
        p = Path(SETTINGS.data_dir) / "sample_live_alarms.csv"
        df = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=LIVE_ALARM_COLS)
    if "alarm" not in df:
        df["alarm"] = "MAINS_FAILURE"
    return df[LIVE_ALARM_COLS]


@lru_cache(maxsize=1)
def tower_areas() -> dict[str, str]:
    """tower_id -> area name (spatial join of tower points on area polygons)."""
    t = towers()
    pts = gpd.GeoDataFrame(t[["tower_id"]], geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326)
    j = gpd.sjoin(pts, areas()[["area_name", "geometry"]], predicate="within", how="left")
    return dict(zip(j.tower_id, j.area_name))


@lru_cache(maxsize=1)
def areas() -> gpd.GeoDataFrame:
    """Admin/feeder area polygons (DS / GN division or CEB area). Kept as a file in both modes."""
    return gpd.read_file(Path(SETTINGS.data_dir) / "areas.geojson").to_crs(4326)


@lru_cache(maxsize=1)
def area_aliases() -> pd.DataFrame:
    """alias -> area. Holds Sinhala/Tamil script names, old names and common misspellings."""
    return _csv("area_aliases.csv")


def clear_cache() -> None:
    for fn in (towers, alarms, generators, site_gensets, areas, area_aliases, tower_areas):
        fn.cache_clear()
