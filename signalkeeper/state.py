"""Shared LangGraph state. Only JSON-friendly types so the checkpointer can persist it."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional, TypedDict

Row = dict[str, Any]


class SKState(TypedDict, total=False):
    # ---- inputs -----------------------------------------------------------
    as_of: str                       # ISO timestamp: "now" for the run
    schedule_rows: list[Row]         # structured CEB/EDL rows: area_text, start, end, kind
    live_alarms: list[Row]           # live OSS alarms: tower_id, alarm (MAINS_FAILURE), raised_ts
    notice_text: str                 # free-text notice (SMS, web page, Sinhala/English)

    # ---- agent outputs ----------------------------------------------------
    outages: list[Row]               # Outage Agent  -> outage_id, area_text, places, start, end, hours, source
    area_matches: list[Row]          # Location Agent-> outage_id, raw, area, score, method
    unmatched_places: list[str]
    affected_towers: list[Row]       # Location Agent-> tower_id, outage_ids, cut_start, cut_end, cut_hours
    forecast: dict[str, Row]         # Forecast Agent-> tower_id: {t0, load_w[], active_users[], revenue_lkr[]}
    forecast_meta: dict[str, Row]    # model run time + age per forecast (daily overwrite check)
    battery: list[Row]               # Battery Agent -> tower_id, backup_h, health, confidence, flags
    impact: list[Row]                # Impact Agent  -> tower_id, subs, downstream_subs, impact_score ...
    plan: list[Row]                  # Planner Agent -> one row per tower incl. rag + actions
    dispatch: list[Row]              # generator assignments
    battery_replacements: list[Row]
    summary: str                     # narrative for NOC

    # ---- human in the loop -----------------------------------------------
    approval: Row                    # {approved: bool, approver: str, tower_ids: [...], note: str}
    tickets: list[Row]

    # ---- control ----------------------------------------------------------
    next: Literal["outage", "location", "forecast", "battery", "impact", "planner",
                  "approval", "alert", "end"]
    stop_reason: Optional[str]
    log: Annotated[list[str], operator.add]   # every agent appends; gives traceability
