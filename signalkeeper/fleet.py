"""Proactive fleet battery check: which towers have the least backup, and which batteries to replace first.

Run on a schedule (daily, or after each night's forecast refresh):  python run_fleet_check.py

For every tower:
  health          learned from age + past mains-failure alarms (same method as the Battery agent)
  worst backup    genset hours + battery drained on the usage forecast, starting at the worst hour of the
                  next 24 h (evening peak drains fastest)
  exposure        how often this tower loses mains (own history; area average if it has none) and how long
                  cuts last in its area
  P(outage)       share of past cuts in the area that last longer than the worst-case backup
  annual loss     expected off-air hours per year x LKR per off-air hour (revenue-drop model; hubs include
                  the towers they feed)
  replacement     battery size that covers the area's P90 cut at peak load, its cost and payback
Tiers (risk based; payback is reported but revenue alone rarely justifies a bank):
  REPLACE_NOW  no usable battery, or health < 0.4, on a tower that loses mains at least once a year and whose
               backup is shorter than most local cuts
  PLAN         expected off-air time >= SK_PLAN_OFFAIR_H hours a year (default 2)
  MONITOR      everything else
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import datasource as ds
from . import models
from . import timeseries as ts
from .agents.battery import learn_health, nameplate_wh
from .agents.impact import children_map, descendants
from .agents.location import tower_areas
from .config import SETTINGS

STD_AH = [150, 200, 300, 400, 600, 800]
H = ts.H


def _site_genset_hours(as_of: pd.Timestamp) -> dict[str, float]:
    gs = ds.site_gensets()
    out = {}
    for _, g in gs.iterrows():
        if g.burn_lph and g.burn_lph > 0:
            out[g.tower_id] = round(float(g.fuel_l) / float(g.burn_lph), 2)
    return out


def run_fleet_check(as_of) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    t = ds.towers().set_index("tower_id")
    ids = t.index.tolist()
    al = ds.alarms()
    al = al[al.mains_fail_ts < as_of]
    by_tower = dict(tuple(al.groupby("tower_id")))
    area_of = tower_areas(ids)

    # exposure: cut frequency per tower (per year) and cut durations per area
    hist = al.dropna(subset=["mains_restore_ts"]).copy()
    hist["dur_h"] = (hist.mains_restore_ts - hist.mains_fail_ts).dt.total_seconds() / 3600
    hist["area"] = hist.tower_id.map(area_of)
    span_y = max((as_of - hist.mains_fail_ts.min()).days / 365.25, 0.25) if len(hist) else 1.0
    freq = (hist.groupby("tower_id").size() / span_y).to_dict()
    area_freq = (hist.groupby("area").size() / hist.groupby("area").tower_id.nunique() / span_y).to_dict()
    area_dur = {a: g.dur_h.to_numpy() for a, g in hist.groupby("area")}
    all_dur = hist.dur_h.to_numpy() if len(hist) else np.array([2.0])

    # forecasts for the next 48 h (drain can run past 24 h)
    load, _ = models.load_forecast(ids, as_of.floor("h"), as_of.floor("h") + 48 * H)
    rev, _ = models.revenue_forecast(ids, as_of.floor("h"), as_of.floor("h") + 24 * H)
    lg = dict(tuple(load.groupby("tower_id"))) if len(load) else {}
    rev_h = rev.groupby("tower_id").revenue_loss_lkr.mean().to_dict() if len(rev) else {}
    ch = children_map()
    gens = _site_genset_hours(as_of)

    rows = []
    for tid in ids:
        tw = t.loc[tid]
        h = learn_health(tw, by_tower.get(tid, al.iloc[0:0]), as_of)
        health = h["health"] if tw.battery_ah > 0 else 0.0
        energy = nameplate_wh(tw.battery_ah) * health if tw.battery_ah > 0 else 0.0
        g_h = gens.get(tid, 0.0)

        if tid in lg:
            f = lg[tid].sort_values("forecast_hour")
            t0, loads = f.forecast_hour.iloc[0], f.load_w.tolist()
            starts = [t0 + i * H for i in range(min(24, len(loads)))]
            drains = [ts.drain_hours(energy, t0, loads, s0 + g_h * H) for s0 in starts]
            k = int(np.argmin(drains))
            worst, worst_at = drains[k], starts[k]
            typical = float(np.median(drains))
            peak_load = max(loads[:24])
        else:
            worst = typical = round(energy / tw.load_w, 2) if tw.load_w else 0.0
            worst_at, peak_load = None, float(tw.load_w) * 1.15
        worst_backup = round(g_h + worst, 2)
        typical_backup = round(g_h + typical, 2)

        area = area_of.get(tid)
        durs = area_dur.get(area, all_dur)
        if len(durs) < 8:
            durs = all_dur
        f_yr = freq.get(tid, area_freq.get(area, 0.0))
        p_out = float((durs > worst_backup).mean())
        exp_down_per_cut = float(np.clip(durs - typical_backup, 0, None).mean())

        fed = descendants(tid, ch)
        lkr_h = rev_h.get(tid, 0.0) + sum(rev_h.get(c, 0.0) for c in fed)
        annual_loss = f_yr * exp_down_per_cut * lkr_h

        # replacement sized for the area's P90 cut at peak load (minus genset cover)
        p90 = float(np.percentile(durs, 90))
        need_h = max(p90 - g_h, 0.5)
        need_ah = need_h * peak_load / (SETTINGS.battery_voltage_v * SETTINGS.depth_of_discharge)
        new_ah = next((a for a in STD_AH if a >= need_ah), STD_AH[-1] * math.ceil(need_ah / STD_AH[-1]))
        new_typical = g_h + nameplate_wh(new_ah) / max(float(np.median(loads[:24])) if tid in lg else tw.load_w, 1)
        loss_after = f_yr * float(np.clip(durs - new_typical, 0, None).mean()) * lkr_h
        cost = new_ah * SETTINGS.battery_cost_lkr_per_ah
        saving = max(annual_loss - loss_after, 0.0)
        payback = cost / saving if saving > 0 else None

        offair_h = f_yr * exp_down_per_cut
        exposed = f_yr >= 1 and p_out > 0.5
        if (tw.battery_ah <= 0 or health < 0.4) and exposed:
            tier = "REPLACE_NOW"
        elif offair_h >= SETTINGS.plan_offair_h:
            tier = "PLAN"
        else:
            tier = "MONITOR"
        if energy <= 0 and g_h <= 0:
            worst_at = None

        rows.append({"tower_id": tid, "area": area, "is_hub": bool(tw.is_hub), "fed_towers": len(fed),
                     "critical_site": tw.critical_site, "battery_ah": int(tw.battery_ah),
                     "health": round(health, 3) if tw.battery_ah > 0 else None,
                     "battery_flags": h["flags"], "site_genset_h": g_h,
                     "worst_backup_h": worst_backup,
                     "worst_hour": worst_at.strftime("%H:%M") if worst_at is not None else None,
                     "typical_backup_h": typical_backup,
                     "cuts_per_year": round(f_yr, 1), "area_p90_cut_h": round(p90, 2),
                     "p_outage_per_cut": round(p_out, 2), "expected_offair_h_per_year": round(offair_h, 1),
                     "lkr_per_offair_h": round(lkr_h, 0), "expected_annual_loss_lkr": round(annual_loss, 0),
                     "recommended_ah": int(new_ah), "replacement_cost_lkr": round(cost, 0),
                     "annual_saving_lkr": round(saving, 0),
                     "payback_years": round(payback, 2) if payback is not None else None,
                     "tier": tier})

    df = pd.DataFrame(rows)
    order = {"REPLACE_NOW": 0, "PLAN": 1, "MONITOR": 2}
    return df.sort_values(["tier", "expected_annual_loss_lkr"], key=lambda c: c.map(order) if c.name == "tier"
                          else -c).reset_index(drop=True)


def summary(df: pd.DataFrame) -> str:
    now = df[df.tier == "REPLACE_NOW"]
    plan = df[df.tier == "PLAN"]
    low = df.nsmallest(5, "worst_backup_h")
    return (f"{len(df)} towers checked. {len(now)} REPLACE_NOW (cost LKR {now.replacement_cost_lkr.sum():,.0f}, "
            f"avoids {now.expected_offair_h_per_year.sum():,.0f} off-air hours and "
            f"LKR {now.annual_saving_lkr.sum():,.0f} revenue a year), {len(plan)} PLAN. "
            f"Least backup: " + ", ".join(f"{r.tower_id} {r.worst_backup_h} h" for r in low.itertuples()) + ". "
            f"Total expected loss LKR {df.expected_annual_loss_lkr.sum():,.0f}/year.")
