"""Battery Agent: how long will each affected tower survive on battery?

backup_h = Ah * V * DoD * health / load_W

health is learned per tower:
  prior     = age-based derating (1 - k * age_years), weight = SETTINGS.prior_weight
  evidence  = past MAINS_FAILURE episodes from the alarm history
      - episode ended in SITE_DOWN  -> observed backup  -> implied health (exact observation)
      - mains restored before down  -> backup >= duration -> lower bound on health (censored)
  health    = weighted mean(prior, observed...) then raised to the best lower bound
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .. import datasource as ds
from .. import timeseries as ts
from ..config import SETTINGS
from ..state import SKState


def nameplate_wh(ah: float) -> float:
    return ah * SETTINGS.battery_voltage_v * SETTINGS.depth_of_discharge


def age_health(install_date, as_of: pd.Timestamp) -> float:
    if pd.isna(install_date):
        return 0.5                                        # unknown age -> pessimistic prior
    age = (as_of - pd.Timestamp(install_date)).days / 365.25
    return float(np.clip(1 - SETTINGS.age_derate_per_year * age, SETTINGS.min_health, 1.0))


def learn_health(tower: pd.Series, events: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    prior = age_health(tower.battery_install_date, as_of)
    wh = nameplate_wh(tower.battery_ah)
    obs, lower = [], []
    quick_down = 0
    for _, e in events.iterrows():
        if pd.notna(e.site_down_ts):
            hrs = (e.site_down_ts - e.mains_fail_ts).total_seconds() / 3600
            if hrs <= 0.1:
                quick_down += 1
            if wh > 0:
                obs.append(hrs * tower.load_w / wh)
        elif pd.notna(e.mains_restore_ts) and wh > 0:
            hrs = (e.mains_restore_ts - e.mains_fail_ts).total_seconds() / 3600
            lower.append(hrs * tower.load_w / wh)

    w = SETTINGS.prior_weight
    health = (prior * w + sum(obs)) / (w + len(obs))
    if lower:
        health = max(health, min(max(lower), 1.0))
    health = float(np.clip(health, SETTINGS.min_health if wh > 0 else 0, 1.0))

    flags = []
    if tower.battery_ah <= 0:
        flags.append("NO_BATTERY")
    if quick_down and tower.battery_ah > 0:
        flags.append("DROPS_WITHIN_6_MIN")                 # inventory says battery, alarms say otherwise
    if obs and np.median(obs) < prior - 0.25:
        flags.append("WORSE_THAN_RECORDS")
    if 0 < tower.battery_ah and health < SETTINGS.weak_battery_health:
        flags.append("WEAK")

    return {"prior_health": round(prior, 3), "health": round(health, 3),
            "n_down_events": len(obs), "n_censored_events": len(lower),
            "confidence": "high" if len(obs) >= 2 else "medium" if (obs or lower) else "low",
            "flags": flags}


def backup_hours(ah: float, load_w: float, health: float) -> float:
    if ah <= 0:
        return 0.05                                         # rectifier hold-up only (~3 min)
    return round(nameplate_wh(ah) * health / load_w, 2)


def battery_agent(state: SKState) -> dict:
    as_of = pd.Timestamp(state["as_of"])
    t = ds.towers().set_index("tower_id")
    al = ds.alarms()
    al = al[al.mains_fail_ts < as_of]
    by_tower = dict(tuple(al.groupby("tower_id")))

    # Battery is needed for affected towers AND for hubs feeding them (hub can be outside the cut area)
    ids = {r["tower_id"] for r in state.get("affected_towers", [])}
    ids |= {t.loc[i, "parent_hub"] for i in ids if t.loc[i, "parent_hub"]}

    fc = state.get("forecast", {})
    cut = {a["tower_id"]: pd.Timestamp(a["cut_start"]) for a in state.get("affected_towers", [])}
    gs = ds.site_gensets().set_index("tower_id")
    rows = []
    for tid in sorted(ids):
        tw = t.loc[tid]
        h = learn_health(tw, by_tower.get(tid, al.iloc[0:0]), as_of)
        energy = nameplate_wh(tw.battery_ah) * h["health"] if tw.battery_ah > 0 else 0.0
        start = cut.get(tid, as_of)                   # upstream hubs outside the cut: time from now

        # 1) fixed site generator runs first (auto-start), battery takes over when its fuel runs out
        genset_h = 0.0
        if tid in gs.index and gs.loc[tid, "burn_lph"] > 0:
            g = gs.loc[tid]
            ref = max(start, g.last_reading_ts) if pd.notna(g.last_reading_ts) else start
            empty_at = ref + pd.Timedelta(hours=float(g.fuel_l) / float(g.burn_lph))
            genset_h = round(max(0.0, (empty_at - start).total_seconds() / 3600), 2)
            if genset_h < 4:
                h["flags"] = h["flags"] + ["GENSET_FUEL_LOW"]
        bat_start = start + pd.Timedelta(hours=genset_h)

        # 2) battery drains on the hourly load forecast (flat average if no forecast)
        flat = backup_hours(tw.battery_ah, tw.load_w, h["health"])
        row = {"tower_id": tid, "battery_ah": int(tw.battery_ah), "load_w": int(tw.load_w),
               "energy_wh": round(energy, 1), "genset_h": genset_h,
               "backup_h_flat": round(genset_h + flat, 2),
               "backup_h_nameplate": backup_hours(tw.battery_ah, tw.load_w, 1.0), **h}
        f = fc.get(tid, {})
        if tw.battery_ah <= 0:
            bat_h, src = 0.05, "none"
            row.update(health=None, prior_health=None)
        elif "load_w" in f:
            bat_h, src = ts.drain_hours(energy, pd.Timestamp(f["t0"]), f["load_w"], bat_start), "forecast"
            row["avg_load_w_in_cut"] = round(sum(f["load_w"]) / len(f["load_w"]), 1)
        else:
            bat_h, src = flat, "flat"
        row.update(battery_h=bat_h, backup_h=round(genset_h + bat_h, 2), load_source=src)
        rows.append(row)

    weak = sum(1 for r in rows if r["flags"])
    n_fc = sum(r["load_source"] == "forecast" for r in rows)
    shifts = [r["backup_h"] - r["backup_h_flat"] for r in rows if r["load_source"] == "forecast"]
    avg_shift = f"{sum(shifts) / len(shifts):+.2f} h" if shifts else "n/a"
    n_gs = sum(r["genset_h"] > 0 for r in rows)
    return {"battery": rows,
            "log": [f"[Battery] backup for {len(rows)} towers (incl. upstream hubs); {n_fc} use the hourly load "
                    f"forecast (avg change vs flat load {avg_shift}); {n_gs} have a fuelled site genset; "
                    f"{weak} flagged"]}
