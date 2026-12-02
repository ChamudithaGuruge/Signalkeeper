"""Post-event learning: compare predicted vs actual tower behaviour, then feed actuals back into alarm history.

Production : actual = alarm_events query for the event window (OSS alarms).
Demo       : simulate_actuals() uses the hidden true battery health in data/_truth_battery_health.csv.

Because the Battery Agent learns health from the alarm history, appending the new episodes means
the next run's estimates are better automatically - no retraining job needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import datasource as ds
from .config import SETTINGS


def simulate_actuals(plan: list[dict], seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    truth = pd.read_csv(Path(SETTINGS.data_dir) / "_truth_battery_health.csv").set_index("tower_id")["true_health"]
    t = ds.towers().set_index("tower_id")
    rows = []
    for p in plan:
        if not p["in_cut_area"]:
            continue
        tw = t.loc[p["tower_id"]]
        s, e = pd.Timestamp(p["cut_start"]), pd.Timestamp(p["cut_end"])
        real_backup = (tw.battery_ah * SETTINGS.battery_voltage_v * SETTINGS.depth_of_discharge *
                       truth[p["tower_id"]] / tw.load_w) if tw.battery_ah > 0 else 0.05
        real_backup *= rng.normal(1, 0.05)
        down = s + pd.Timedelta(hours=real_backup)
        rows.append({"event_id": f"{p['tower_id']}_{s:%Y%m%d%H%M}", "tower_id": p["tower_id"],
                     "mains_fail_ts": s, "site_down_ts": down if down < e else pd.NaT, "mains_restore_ts": e})
    return pd.DataFrame(rows)


def evaluate(plan: list[dict], actual: pd.DataFrame) -> dict:
    pred = pd.DataFrame([p for p in plan if p["in_cut_area"]])[["tower_id", "cut_start", "cut_end", "backup_h"]]
    df = pred.merge(actual, on="tower_id", how="inner")
    df["pred_down"] = (df.backup_h < (pd.to_datetime(df.cut_end) - pd.to_datetime(df.cut_start)).dt.total_seconds() / 3600)
    df["act_down"] = df.site_down_ts.notna()
    both = df[df.pred_down & df.act_down].copy()
    both["err_min"] = ((pd.to_datetime(both.cut_start) + pd.to_timedelta(both.backup_h, unit="h"))
                       - both.site_down_ts).dt.total_seconds() / 60
    tp = int((df.pred_down & df.act_down).sum())
    fp = int((df.pred_down & ~df.act_down).sum())
    fn = int((~df.pred_down & df.act_down).sum())
    return {"towers": len(df), "true_pos": tp, "false_alarm": fp, "missed": fn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "fail_time_mae_min": round(float(both.err_min.abs().mean()), 1) if len(both) else None,
            "fail_time_bias_min": round(float(both.err_min.mean()), 1) if len(both) else None,
            "worst": both.reindex(both.err_min.abs().sort_values(ascending=False).index)
                         [["tower_id", "backup_h", "err_min"]].round(1).head(5).to_dict("records")}


def append_to_history(actual: pd.DataFrame) -> int:
    """CSV mode: append to data/alarms.csv. Impala mode: INSERT into the alarm-episode table instead."""
    path = Path(SETTINGS.data_dir) / "alarms.csv"
    hist = pd.read_csv(path)
    new = actual[~actual.event_id.isin(hist.event_id)].copy()
    for c in ("mains_fail_ts", "site_down_ts", "mains_restore_ts"):
        new[c] = pd.to_datetime(new[c]).dt.strftime("%Y-%m-%d %H:%M").fillna("")
    pd.concat([hist, new], ignore_index=True).to_csv(path, index=False)
    ds.clear_cache()
    return len(new)
