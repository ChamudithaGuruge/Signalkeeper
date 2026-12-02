"""SignalKeeper LangGraph: supervisor-routed agent team with a human approval gate.

            ┌──────────── supervisor ◄───────────────────────────┐
            │  (decides next agent from state, stops early)     │
            ▼                                                    │
  outage → location → forecast → battery → impact → planner → approval ─(interrupt)─► alert → END
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agents.alert import alert_agent
from .agents.battery import battery_agent
from .agents.forecast import forecast_agent
from .agents.impact import impact_agent
from .agents.location import location_agent
from .agents.outage import outage_agent
from .agents.planner import planner_agent
from .state import SKState

def to_py(obj):
    """Make agent output checkpoint-safe: numpy / pandas scalars -> plain Python."""
    if isinstance(obj, dict):
        return {k: to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if obj is pd.NaT or (isinstance(obj, float) and np.isnan(obj)):
        return None
    return obj


def _safe(fn):
    def node(state):
        return to_py(fn(state))
    node.__name__ = fn.__name__
    return node


AGENTS = {"outage": outage_agent, "location": location_agent, "forecast": forecast_agent,
          "battery": battery_agent,
          "impact": impact_agent, "planner": planner_agent, "alert": alert_agent}


def supervisor(state: SKState) -> dict:
    """Deterministic router: inspects what is done, validates it, and picks the next agent."""
    if "outages" not in state:
        return {"next": "outage"}
    if not state["outages"]:
        return {"next": "end", "stop_reason": "No active or upcoming power cuts.",
                "log": ["[Supervisor] stop: no outages"]}
    if "affected_towers" not in state:
        return {"next": "location"}
    if not state["affected_towers"]:
        return {"next": "end", "stop_reason": "Power cuts do not touch any tower area.",
                "log": ["[Supervisor] stop: no towers in affected areas"]}
    if "forecast" not in state:
        return {"next": "forecast"}
    if "battery" not in state:
        return {"next": "battery"}
    if "impact" not in state:
        return {"next": "impact"}
    if "plan" not in state:
        return {"next": "planner"}
    if "approval" not in state:
        if not any(p["rag"] != "GREEN" for p in state["plan"]):
            return {"next": "end", "stop_reason": "All towers have enough battery. Monitoring only.",
                    "log": ["[Supervisor] stop: everything GREEN"]}
        return {"next": "approval"}
    if not state["approval"].get("approved") or not state["approval"].get("tower_ids"):
        return {"next": "end", "stop_reason": "Plan rejected by engineer.", "log": ["[Supervisor] stop: rejected"]}
    if "tickets" not in state:
        return {"next": "alert"}
    return {"next": "end", "stop_reason": "Completed.", "log": ["[Supervisor] done"]}


def human_approval(state: SKState) -> dict:
    """Pause the graph. Resume with Command(resume={"approved": bool, "approver": str, "tower_ids": [...], "note": str})."""
    actionable = [p["tower_id"] for p in state["plan"] if p["rag"] != "GREEN"]
    decision = interrupt({"question": "Approve SignalKeeper plan?", "summary": state.get("summary", ""),
                          "actionable_tower_ids": actionable})
    if decision is True:
        decision = {"approved": True, "approver": "unknown", "tower_ids": actionable}
    decision = dict(decision or {})
    decision.setdefault("tower_ids", actionable if decision.get("approved") else [])
    return {"approval": decision,
            "log": [f"[Approval] {'APPROVED' if decision.get('approved') else 'REJECTED'} by "
                    f"{decision.get('approver')} for {len(decision['tower_ids'])} towers"]}


def build_graph(checkpointer=None):
    g = StateGraph(SKState)
    g.add_node("supervisor", supervisor)
    for name, fn in AGENTS.items():
        g.add_node(name, _safe(fn))
        g.add_edge(name, "supervisor")
    g.add_node("approval", human_approval)
    g.add_edge("approval", "supervisor")
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"],
                            {**{n: n for n in AGENTS}, "approval": "approval", "end": END})
    return g.compile(checkpointer=checkpointer or InMemorySaver())


__all__ = ["build_graph", "Command"]
