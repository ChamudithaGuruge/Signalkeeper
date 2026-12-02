"""Run SignalKeeper from the command line.

  python run_cli.py --schedule data/sample_ceb_schedule.csv --as-of "2026-11-04 07:00"
  python run_cli.py --notice data/sample_ceb_notice.txt --approve --approver "Eng. Perera"
  python run_cli.py --schedule data/sample_ceb_schedule.csv --approve --towers CMB1042,CMB1131
"""
from __future__ import annotations

import argparse
import json
import uuid

import pandas as pd

from signalkeeper.config import SETTINGS
from signalkeeper.graph import Command, build_graph


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", help="CSV with area_text,start,end,kind")
    ap.add_argument("--notice", help="free-text notice file (English/Sinhala/Tamil)")
    ap.add_argument("--live-alarms", help="CSV of open MAINS_FAILURE alarms: tower_id,alarm,raised_ts (unplanned cut)")
    ap.add_argument("--as-of", default=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
    ap.add_argument("--approve", action="store_true", help="approve the plan (otherwise reject)")
    ap.add_argument("--approver", default="cli-user")
    ap.add_argument("--towers", help="comma list to approve only some towers")
    a = ap.parse_args()

    inp = {"as_of": pd.Timestamp(a.as_of).isoformat(), "log": []}
    if a.schedule:
        inp["schedule_rows"] = pd.read_csv(a.schedule).fillna("").to_dict("records")
    if a.live_alarms:
        from signalkeeper import datasource as ds
        inp["live_alarms"] = ds.live_alarms(a.live_alarms).to_dict("records")
    if a.notice:
        inp["notice_text"] = open(a.notice, encoding="utf-8").read()

    graph = build_graph()
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    state = graph.invoke(inp, cfg)

    print("\n".join(state.get("log", [])))
    if "__interrupt__" not in state:
        print("\nSTOP:", state.get("stop_reason"))
        return

    plan = pd.DataFrame(state["plan"])
    for o in state["outages"]:
        if o.get("kind") == "unplanned":
            r = o["restoration"]
            print(f"UNPLANNED {o['outage_id']}: {o['area_text']} running {o['elapsed_h']} h; restoration P50 "
                  f"{r['p50_h']} h / P75 {r['p75_h']} h / P90 {r['p90_h']} h ({r['episodes']} past cuts) "
                  f"-> planning end {o['end'][11:16]}")
    cols = ["tower_id", "rag", "area", "cut_hours", "genset_h", "backup_h_flat", "backup_h", "down_hours", "lead_time_h",
            "revenue_at_risk_lkr", "downstream_revenue_lkr", "residual_revenue_lkr", "rag_after_actions", "actions"]
    pd.set_option("display.width", 320, "display.max_colwidth", 110)
    print("\n=== PLAN (top 20 by risk) ===")
    print(plan[cols].head(20).to_string(index=False))
    print("\n=== GENERATOR DISPATCH ===")
    print(pd.DataFrame(state["dispatch"]).to_string(index=False) if state["dispatch"] else "none")
    print("\n=== BATTERY REPLACEMENTS ===")
    print(pd.DataFrame(state["battery_replacements"]).head(10).to_string(index=False))
    print("\n=== SUMMARY ===\n" + state["summary"])

    towers = a.towers.split(",") if a.towers else None
    decision = {"approved": a.approve, "approver": a.approver, "note": "cli"}
    if towers:
        decision["tower_ids"] = towers
    final = graph.invoke(Command(resume=decision), cfg)
    print("\n" + "\n".join(final["log"][-3:]))
    print("STOP:", final.get("stop_reason"))
    if final.get("tickets"):
        print(f"Tickets written to {SETTINGS.output_dir / 'tickets.jsonl'}")
        print(json.dumps(final["tickets"][0], indent=2, default=str)[:1200])


if __name__ == "__main__":
    main()
