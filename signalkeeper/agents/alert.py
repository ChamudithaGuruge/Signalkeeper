"""Alert Agent: runs ONLY after an engineer approves. Creates field tickets and NOC/regional notifications.

Integrations are pluggable: by default tickets go to outputs/tickets.jsonl and messages to outputs/notifications.jsonl.
Set SK_TICKET_WEBHOOK / SK_NOTIFY_WEBHOOK to POST them to the real ticketing / SMS / chat gateway.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime

from ..config import SETTINGS
from ..state import SKState


def _post(url: str, payload: dict) -> bool:
    try:
        import urllib.request

        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
        return True
    except Exception:
        return False


def _write(name: str, rows: list[dict]) -> None:
    with open(SETTINGS.output_dir / name, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")


def alert_agent(state: SKState) -> dict:
    ap = state.get("approval") or {}
    approved_ids = set(ap.get("tower_ids") or [])
    plan = {p["tower_id"]: p for p in state.get("plan", [])}
    disp = {d["tower_id"]: d for d in state.get("dispatch", [])}
    run_id = uuid.uuid4().hex[:8]
    now = datetime.now().isoformat(timespec="seconds")

    tickets, notes = [], []
    for tid in plan:                                   # plan is already sorted by risk
        if tid not in approved_ids:
            continue
        p = plan[tid]
        if not p or p["rag"] == "GREEN":
            continue
        t = {"ticket_id": f"SK-{run_id}-{tid}", "created": now, "tower_id": tid, "name": p["name"],
             "priority": "P1" if p["rag"] == "RED" else "P2", "rag": p["rag"],
             "predicted_fail_at": p["predicted_fail_at"], "down_hours": p["down_hours"],
             "actions": p["actions"], "generator": disp.get(tid, {}).get("generator_id"),
             "approved_by": ap.get("approver"), "approval_note": ap.get("note", ""),
             "evidence": {"backup_h": p["backup_h"], "health": p["health"], "cut_hours": p["cut_hours"],
                          "reasons": p["reasons"], "outage_ids": p["outage_ids"]}}
        tickets.append(t)

    if tickets:
        reds = [t for t in tickets if t["priority"] == "P1"]
        notes.append({"to": "NOC", "created": now,
                      "text": f"SignalKeeper: {len(tickets)} tickets ({len(reds)} P1) approved by {ap.get('approver')}. "
                              f"First failure {min(t['predicted_fail_at'] for t in tickets if t['predicted_fail_at'])}."})
        gens = [t for t in tickets if t["generator"]]
        if gens:
            notes.append({"to": "Regional field team", "created": now,
                          "text": "Generator moves: " + "; ".join(f"{t['generator']} -> {t['tower_id']}" for t in gens)})

    tw, nw = os.getenv("SK_TICKET_WEBHOOK"), os.getenv("SK_NOTIFY_WEBHOOK")
    for t in tickets:
        t["pushed"] = _post(tw, t) if tw else False
    for n in notes:
        n["pushed"] = _post(nw, n) if nw else False
    _write("tickets.jsonl", tickets)
    _write("notifications.jsonl", notes)
    _write("audit.jsonl", [{"run_id": run_id, "time": now, "approval": ap, "tickets": [t["ticket_id"] for t in tickets],
                            "log": state.get("log", [])}])
    return {"tickets": tickets,
            "log": [f"[Alert] {len(tickets)} tickets, {len(notes)} notifications (approved by {ap.get('approver')})"]}
