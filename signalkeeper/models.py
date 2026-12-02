"""Client for the on-prem forecast models. The models stay in the cluster; SignalKeeper only reads their output.

Each model is reached in the first available way:
  1. REST endpoint  SK_LOAD_FORECAST_URL / SK_REVENUE_MODEL_URL   (CML / KServe / MLflow / FastAPI)
  2. Impala table   when SK_DATA_BACKEND=impala                    (Spark job writes forecasts on a schedule)
  3. CSV            data/tower_load_forecast.csv, data/tower_revenue_forecast.csv  (demo / dummy data)

REST contract (both models):
  POST {"tower_ids": [...], "start": "YYYY-MM-DD HH:MM", "end": "YYYY-MM-DD HH:MM", "freq": "1h"}
  load    -> {"rows": [{"tower_id", "forecast_hour", "load_w", "active_users"}, ...]}
  revenue -> {"rows": [{"tower_id", "forecast_hour", "revenue_loss_lkr"}, ...]}
"""
from __future__ import annotations

import json
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import SETTINGS

LOAD_URL = os.getenv("SK_LOAD_FORECAST_URL", "")
REV_URL = os.getenv("SK_REVENUE_MODEL_URL", "")
TOKEN = os.getenv("SK_MODEL_TOKEN", "")

LOAD_COLS = ["tower_id", "forecast_hour", "load_w", "active_users"]
REV_COLS = ["tower_id", "forecast_hour", "revenue_loss_lkr"]


def _rest(url: str, tower_ids: list[str], start, end) -> pd.DataFrame:
    body = json.dumps({"tower_ids": tower_ids, "start": f"{pd.Timestamp(start):%Y-%m-%d %H:%M}",
                       "end": f"{pd.Timestamp(end):%Y-%m-%d %H:%M}", "freq": "1h"}).encode()
    headers = {"Content-Type": "application/json"}
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers), timeout=60) as r:
        return pd.DataFrame(json.loads(r.read())["rows"])


def _impala(table: str, cols: list[str], tower_ids: list[str], start, end) -> pd.DataFrame:
    from impala.dbapi import connect

    ids = ",".join(f"'{t}'" for t in tower_ids if t.replace("_", "").isalnum())   # ids come from inventory
    sql = (f"SELECT {', '.join(cols)} FROM {SETTINGS.impala_db}.{table} "
           f"WHERE tower_id IN ({ids}) AND forecast_hour >= '{pd.Timestamp(start):%Y-%m-%d %H:%M:%S}' "
           f"AND forecast_hour < '{pd.Timestamp(end):%Y-%m-%d %H:%M:%S}'")
    conn = connect(host=SETTINGS.impala_host, port=SETTINGS.impala_port, auth_mechanism=SETTINGS.impala_auth,
                   use_ssl=True, kerberos_service_name="impala")
    try:
        return pd.read_sql(sql, conn)
    finally:
        conn.close()


@lru_cache(maxsize=2)
def _csv(name: str) -> pd.DataFrame:
    p = Path(SETTINGS.data_dir) / name
    return pd.read_csv(p, parse_dates=["forecast_hour"]) if p.exists() else pd.DataFrame()


def _get(url, table, csv_name, cols, tower_ids, start, end) -> tuple[pd.DataFrame, str]:
    start, end = pd.Timestamp(start).floor("h"), pd.Timestamp(end).ceil("h")
    if url:
        df, src = _rest(url, tower_ids, start, end), "rest"
    elif SETTINGS.data_backend == "impala":
        df, src = _impala(table, cols, tower_ids, start, end), "impala"
    else:
        df, src = _csv(csv_name), "csv"
        if not df.empty:
            df = df[df.tower_id.isin(tower_ids) & (df.forecast_hour >= start) & (df.forecast_hour < end)]
    if df.empty:
        return pd.DataFrame(columns=cols), src
    keep = cols + (["generated_at"] if "generated_at" in df else [])
    df = df[keep].copy()
    df["forecast_hour"] = pd.to_datetime(df["forecast_hour"])
    if "generated_at" in df:
        df["generated_at"] = pd.to_datetime(df["generated_at"], errors="coerce")
    return df, src


def load_forecast(tower_ids, start, end):
    return _get(LOAD_URL, "tower_load_forecast", "tower_load_forecast.csv", LOAD_COLS, tower_ids, start, end)


def revenue_forecast(tower_ids, start, end):
    return _get(REV_URL, "tower_revenue_forecast", "tower_revenue_forecast.csv", REV_COLS, tower_ids, start, end)


def clear_cache() -> None:
    _csv.cache_clear()
