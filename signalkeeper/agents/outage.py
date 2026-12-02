"""Outage Agent: turn CEB/EDL schedules (structured rows or free text) into clean outage windows.

LLM (if configured) handles messy notices. Rules always run as a fallback / validator.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timedelta

import pandas as pd

from .. import llm
from .. import restoration
from ..state import SKState

LIVE_DEFAULT_H = float(os.getenv("SK_LIVE_DEFAULT_H", 4))  # live fault with unknown restoration time
_LINE_RE = re.compile(
    r"(?P<d1>\d{4}-\d{2}-\d{2})\s+(?P<t1>\d{1,2}[:.]\d{2})\s*(?:to|-|–|until)\s*"
    r"(?:(?P<d2>\d{4}-\d{2}-\d{2})\s+)?(?P<t2>\d{1,2}[:.]\d{2})\s*[:\-–]?\s*(?P<areas>.+)", re.I)
_SPLIT_RE = re.compile(r",|;|/|\band\b|\bසහ\b|\s-\s|\(|\)", re.I)
_NOISE = re.compile(r"\b(area|areas|surrounding|town|by roads?|portion|feeder|and|jn|junction|rd|road|"
                    r"storm damage|restoration time.*|not known|ආශ්‍රිත ප්‍රදේශ|නගරය)\b", re.I)

SYSTEM = """You extract power interruption windows from Sri Lankan electricity (CEB/EDL/LECO) notices.
Notices may be English, Sinhala or Tamil and contain road names, junctions and misspelled town names.
For every interruption output an object:
{"area_text": <original text>, "places": [<town / suburb names only, in English, no roads or junctions>],
 "start": "YYYY-MM-DD HH:MM", "end": "YYYY-MM-DD HH:MM" or null, "kind": "scheduled" | "live"}
Return a JSON list."""


def _ts(d: str, t: str) -> datetime:
    return datetime.strptime(f"{d} {t.replace('.', ':')}", "%Y-%m-%d %H:%M")


def rule_places(area_text: str) -> list[str]:
    """Cheap tokeniser: split on separators, drop road/junction noise; Location Agent fuzzy-matches the rest."""
    out = []
    for part in _SPLIT_RE.split(area_text or ""):
        p = _NOISE.sub(" ", part or "").strip(" .:-")
        p = re.sub(r"\s+", " ", p)
        if p and not re.search(r"\b(from|to)\b", p, re.I) and len(p) > 2:
            out.append(p)
    return out


def parse_notice_rules(text: str) -> list[dict]:
    rows = []
    for line in (text or "").splitlines():
        m = _LINE_RE.search(line)
        if not m:
            continue
        start = _ts(m["d1"], m["t1"])
        end = _ts(m["d2"] or m["d1"], m["t2"])
        if end <= start:            # crosses midnight
            end += timedelta(days=1)
        rows.append({"area_text": m["areas"].strip(), "start": start, "end": end, "kind": "scheduled"})
    return rows


def _normalise(rows: list[dict], source: str, as_of: datetime) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        start = pd.to_datetime(r.get("start"), errors="coerce")
        end = pd.to_datetime(r.get("end"), errors="coerce") if r.get("end") else pd.NaT
        if pd.isna(start):
            continue
        kind = (r.get("kind") or "scheduled").lower()
        estimated = False
        if pd.isna(end):
            end, estimated = start + pd.Timedelta(hours=LIVE_DEFAULT_H), True
        if end <= as_of:            # already over
            continue
        places = r.get("places") or rule_places(r.get("area_text", ""))
        out.append({
            "outage_id": f"{source[:3].upper()}-{i + 1:03d}",
            "area_text": r.get("area_text", ""),
            "places": places,
            "start": start.isoformat(), "end": end.isoformat(),
            "hours": round((end - start).total_seconds() / 3600, 2),
            "kind": kind, "end_estimated": estimated, "source": source,
        })
    return out


def outage_agent(state: SKState) -> dict:
    as_of = pd.Timestamp(state["as_of"])
    rows, method = [], []

    if state.get("schedule_rows"):
        rows += [dict(r) for r in state["schedule_rows"]]
        method.append(f"{len(state['schedule_rows'])} structured rows")

    if state.get("notice_text"):
        parsed = llm.chat_json(SYSTEM, state["notice_text"]) if llm.available() else None
        if isinstance(parsed, list) and parsed:
            rows += parsed
            method.append(f"LLM parsed notice -> {len(parsed)}")
        else:
            rr = parse_notice_rules(state["notice_text"])
            rows += rr
            method.append(f"rule parsed notice -> {len(rr)}")

    # LLM place extraction for structured rows too (handles Sinhala / roads) when available
    if llm.available():
        for r in rows:
            if not r.get("places"):
                res = llm.chat_json(SYSTEM, f"{r.get('start')} to {r.get('end')}: {r.get('area_text')}")
                if isinstance(res, list) and res and res[0].get("places"):
                    r["places"] = res[0]["places"]

    outages = _normalise(rows, "ceb", as_of)
    # de-duplicate the same interruption arriving from both CSV and notice:
    # same window + at least one shared place -> merge place lists
    uniq: list[dict] = []
    for o in outages:
        places = {p.lower() for p in o["places"]}
        dup = next((u for u in uniq if u["start"] == o["start"] and u["end"] == o["end"]
                    and places & {p.lower() for p in u["places"]}), None)
        if dup:
            dup["places"] += [p for p in o["places"] if p.lower() not in {q.lower() for q in dup["places"]}]
            dup["source"] = "ceb+notice"
        else:
            uniq.append(o)
    for i, o in enumerate(uniq):
        o["outage_id"] = f"OUT-{i + 1:03d}"

    unplanned = unplanned_outages(state.get("live_alarms") or [], as_of)
    if unplanned:
        method.append(f"{sum(len(u['tower_ids']) for u in unplanned)} live MAINS_FAILURE alarms "
                      f"-> {len(unplanned)} unplanned cuts")
    uniq += unplanned

    return {"outages": uniq,
            "log": [f"[Outage] {'; '.join(method) or 'no input'} -> {len(uniq)} active/upcoming outages"]}


def unplanned_outages(alarms: list[dict], as_of: pd.Timestamp) -> list[dict]:
    """Group live MAINS_FAILURE alarms by area into unplanned cuts; end time learned from alarm history."""
    from .location import tower_areas                  # local import avoids a cycle

    rows = [a for a in alarms if str(a.get("alarm", "MAINS_FAILURE")).upper() == "MAINS_FAILURE"
            and pd.notna(pd.to_datetime(a.get("raised_ts"), errors="coerce"))]
    if not rows:
        return []
    df = pd.DataFrame(rows)
    df["raised_ts"] = pd.to_datetime(df["raised_ts"])
    df = df[df.raised_ts <= as_of]
    df["area"] = df.tower_id.map(tower_areas(df.tower_id.tolist()))
    out = []
    for i, (area, g) in enumerate(df.groupby("area")):
        start = g.raised_ts.min()
        elapsed = (as_of - start).total_seconds() / 3600
        est = restoration.estimate(g.tower_id.tolist(), elapsed)
        known_end = pd.to_datetime(g["expected_end"], errors="coerce").max() if "expected_end" in g else pd.NaT
        if pd.notna(known_end) and known_end > start:            # engineer typed a restoration time
            end, estimated = known_end, False
        else:
            end, estimated = start + pd.Timedelta(hours=est["p75_h"]), True
        src = g["source"].iloc[0] if "source" in g and pd.notna(g["source"].iloc[0]) else "live_alarms"
        label = "entered by NOC" if src == "manual" else "no CEB/EDL notice"
        note = f" - {g['note'].iloc[0]}" if "note" in g and isinstance(g["note"].iloc[0], str) and g["note"].iloc[0] else ""
        out.append({"outage_id": f"UNP-{i + 1:03d}",
                    "area_text": f"Unplanned mains failure in {area} ({len(g)} towers, {label}){note}",
                    "places": [], "tower_ids": sorted(g.tower_id),
                    "start": start.isoformat(), "end": end.isoformat(),
                    "hours": round((end - start).total_seconds() / 3600, 2),
                    "kind": "unplanned", "end_estimated": estimated, "source": src,
                    "elapsed_h": round(elapsed, 2), "restoration": est})
    return out
