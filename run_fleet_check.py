"""Proactive fleet battery check. Schedule it daily, after the forecast models refresh.

  python run_fleet_check.py                         # as of now
  python run_fleet_check.py --as-of "2026-11-04 07:00"

Windows Task Scheduler (daily 06:30):
  schtasks /Create /SC DAILY /ST 06:30 /TN SignalKeeperFleet ^
     /TR "C:\\dev\\signalkeeper\\.venv\\Scripts\\python.exe C:\\dev\\signalkeeper\\run_fleet_check.py"
Linux cron:  30 6 * * *  cd /opt/signalkeeper && .venv/bin/python run_fleet_check.py
"""
from __future__ import annotations

import argparse

import pandas as pd

from signalkeeper.config import SETTINGS
from signalkeeper.fleet import run_fleet_check, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
    a = ap.parse_args()
    as_of = pd.Timestamp(a.as_of)

    df = run_fleet_check(as_of)
    out = SETTINGS.output_dir / f"fleet_health_{as_of:%Y%m%d}.csv"
    df.to_csv(out, index=False)

    pd.set_option("display.width", 260, "display.max_colwidth", 40)
    cols = ["tower_id", "tier", "area", "is_hub", "battery_ah", "health", "site_genset_h", "worst_backup_h",
            "worst_hour", "cuts_per_year", "p_outage_per_cut", "expected_offair_h_per_year", "expected_annual_loss_lkr", "recommended_ah",
            "replacement_cost_lkr", "payback_years"]
    print("=== REPLACEMENT PRIORITY (top 15) ===")
    print(df[cols].head(15).to_string(index=False))
    print("\n=== LEAST BACKUP POWER (worst hour, next 24 h) ===")
    print(df.nsmallest(10, "worst_backup_h")[["tower_id", "battery_ah", "health", "site_genset_h",
                                                "worst_backup_h", "worst_hour", "tier"]].to_string(index=False))
    print("\n" + summary(df))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
