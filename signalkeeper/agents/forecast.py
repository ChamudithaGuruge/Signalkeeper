"""Forecast Agent: pulls the on-prem model outputs for every tower that could be hit by this event.

Scope = towers in the cut areas + the hubs that feed them + every tower fed by an affected hub
(those lose service if the hub dies, so their revenue matters).

state["forecast"][tower_id] = {"t0": iso of first hour, "load_w": [...], "active_users": [...],
                               "revenue_lkr": [...]}   # one value per hour across the event window
"""
from __future__ import annotations

import pandas as pd

from .. import datasource as ds
from .. import models
from ..config import SETTINGS
from ..state import SKState
from .impact import children_map, descendants


def forecast_agent(state: SKState) -> dict:
    aff = state.get("affected_towers", [])
    t = ds.towers().set_index("tower_id")
    ch = children_map()
    ids = {a["tower_id"] for a in aff}
    ids |= {t.loc[i, "parent_hub"] for i in list(ids) if t.loc[i, "parent_hub"]}
    for i in list(ids):
        ids |= set(descendants(i, ch))
    ids = sorted(ids)

    start = min(pd.Timestamp(a["cut_start"]) for a in aff).floor("h")
    end = max(pd.Timestamp(a["cut_end"]) for a in aff).ceil("h")
    hours = pd.date_range(start, end, freq="h", inclusive="left")

    errors = []
    try:
        load, load_src = models.load_forecast(ids, start, end)
    except Exception as e:                       # model endpoint down -> agents fall back to flat load
        load, load_src = pd.DataFrame(columns=models.LOAD_COLS), "error"
        errors.append(f"load model: {e}")
    try:
        rev, rev_src = models.revenue_forecast(ids, start, end)
    except Exception as e:
        rev, rev_src = pd.DataFrame(columns=models.REV_COLS), "error"
        errors.append(f"revenue model: {e}")

    out: dict[str, dict] = {}
    lg = dict(tuple(load.groupby("tower_id"))) if len(load) else {}
    rg = dict(tuple(rev.groupby("tower_id"))) if len(rev) else {}
    for tid in ids:
        rec: dict = {"t0": start.isoformat()}
        if tid in lg:
            s = lg[tid].set_index("forecast_hour").reindex(hours).ffill().bfill()
            rec["load_w"] = [round(float(v), 1) for v in s.load_w]
            rec["active_users"] = [int(v) for v in s.active_users]
        if tid in rg:
            s = rg[tid].set_index("forecast_hour").reindex(hours).ffill().bfill()
            rec["revenue_lkr"] = [round(float(v), 2) for v in s.revenue_loss_lkr]
        if len(rec) > 1:
            out[tid] = rec

    # TS forecasts are overwritten daily: warn when the latest run is older than SK_FORECAST_MAX_AGE_H
    as_of = pd.Timestamp(state["as_of"])
    meta = {}
    for name, df in (("load", load), ("revenue", rev)):
        if "generated_at" in df and df["generated_at"].notna().any():
            gen = df["generated_at"].max()
            age = round((as_of - gen).total_seconds() / 3600, 1)
            meta[name] = {"generated_at": gen.isoformat(), "age_h": age,
                          "stale": age > SETTINGS.forecast_max_age_h}
    stale = [k for k, v in meta.items() if v["stale"]]

    n_load = sum("load_w" in r for r in out.values())
    n_rev = sum("revenue_lkr" in r for r in out.values())
    msg = (f"[Forecast] window {start:%H:%M}-{end:%H:%M} ({len(hours)} h): load forecast for {n_load}/{len(ids)} "
           f"towers via {load_src}, revenue forecast for {n_rev}/{len(ids)} via {rev_src}")
    if meta:
        msg += "; model run age " + ", ".join(f"{k} {v['age_h']} h" for k, v in meta.items())
    if stale:
        msg += f"; WARNING stale forecast ({', '.join(stale)}) - check the daily model job"
    if errors:
        msg += f"; errors: {errors}"
    return {"forecast": out, "forecast_meta": meta, "log": [msg]}
