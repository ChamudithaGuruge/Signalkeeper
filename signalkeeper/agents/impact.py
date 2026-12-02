"""Impact Agent: who suffers if a tower goes down?

impact_score = own subscribers
             + subscribers of every tower fed through it (hubs; full sub-tree)
             + critical-site bonus (hospital, police, DMC, water pumping ...)
"""
from __future__ import annotations

from collections import defaultdict

from .. import datasource as ds
from ..config import SETTINGS
from ..state import SKState


def children_map() -> dict[str, list[str]]:
    t = ds.towers()
    ch: dict[str, list[str]] = defaultdict(list)
    for tid, parent in zip(t.tower_id, t.parent_hub):
        if parent:
            ch[parent].append(tid)
    return ch


def descendants(tid: str, ch: dict[str, list[str]]) -> list[str]:
    out, stack = [], list(ch.get(tid, []))
    while stack:
        c = stack.pop()
        out.append(c)
        stack.extend(ch.get(c, []))
    return out


def impact_agent(state: SKState) -> dict:
    t = ds.towers().set_index("tower_id")
    ch = children_map()
    ids = [b["tower_id"] for b in state.get("battery", [])]
    rows = []
    for tid in ids:
        tw = t.loc[tid]
        desc = descendants(tid, ch)
        down_subs = int(t.loc[desc, "subscribers"].sum()) if desc else 0
        crit_desc = [d for d in desc if t.loc[d, "critical_site"]]
        crit = bool(tw.critical_site) or bool(crit_desc)
        score = tw.subscribers + down_subs + (SETTINGS.critical_site_bonus_subs if crit else 0)
        rows.append({"tower_id": tid, "name": tw["name"], "lat": float(tw.lat), "lon": float(tw.lon),
                     "subscribers": int(tw.subscribers), "is_hub": bool(tw.is_hub),
                     "parent_hub": tw.parent_hub, "downstream_towers": desc,
                     "downstream_subs": down_subs, "critical_site": tw.critical_site,
                     "critical_downstream": crit_desc, "impact_score": float(score)})
    n_hubs = sum(r["is_hub"] for r in rows)
    n_crit = sum(bool(r["critical_site"]) for r in rows)
    return {"impact": rows,
            "log": [f"[Impact] {len(rows)} towers scored; {n_hubs} hubs, {n_crit} critical sites in scope"]}
