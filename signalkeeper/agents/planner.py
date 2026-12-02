"""Planner Agent: predict who goes down, rank Red/Amber/Green by revenue at risk and build the action plan.

down window   = own [cut_start + backup_h, cut_end]  UNION  parent hub's down window
revenue risk  = revenue-drop model output summed over the down window (LKR)
                hubs also carry the revenue of every tower they take down with them
priority      = revenue risk (+ critical-site weight)        [fallback: down_h * subscribers * LKR/sub-hour]
RAG           = GREEN: stays up | RED: hub feeding others, critical site, or revenue risk >= SK_RED_REVENUE_LKR
                | AMBER: other towers that go down
Actions       = generator dispatch (greedy by priority, picks the generator that saves the most LKR)
                -> power-save mode (battery re-simulated at 75 % forecast load) -> neighbour cover
                -> battery replacement list
After actions every tower's remaining down window is recomputed (own + hub), so GREEN/AMBER/RED after
actions is consistent.
"""
from __future__ import annotations

import pandas as pd

from .. import datasource as ds
from .. import llm
from .. import timeseries as ts
from ..config import SETTINGS
from ..geo import haversine_km
from ..state import SKState

H = ts.H
Win = tuple[pd.Timestamp, pd.Timestamp]


def _eta(gen: pd.Series, lat: float, lon: float, now: pd.Timestamp) -> tuple[pd.Timestamp, float]:
    km = haversine_km(gen.lat, gen.lon, lat, lon) * SETTINGS.road_factor
    return now + (SETTINGS.generator_mobilise_h + km / SETTINGS.generator_speed_kmh) * H, round(km, 1)


def gen_runtime_h(g: pd.Series) -> float | None:
    """Hours of fuel left in a mobile generator (None if fuel telemetry is missing)."""
    if pd.isna(g.get("fuel_l")) or pd.isna(g.get("burn_lph")) or not g.get("burn_lph"):
        return None
    return round(float(g.fuel_l) / float(g.burn_lph), 1)


def lkr(v: float) -> str:
    return f"LKR {v / 1e6:.2f}M" if v >= 1e6 else f"LKR {v:,.0f}"


def build_plan(state: SKState) -> dict:
    now = pd.Timestamp(state["as_of"])
    towers = ds.towers().set_index("tower_id")
    aff = {r["tower_id"]: r for r in state.get("affected_towers", [])}
    bat = {r["tower_id"]: r for r in state.get("battery", [])}
    imp = {r["tower_id"]: r for r in state.get("impact", [])}
    fc = state.get("forecast", {})

    def revenue(tid: str, wins: list[Win]) -> float | None:
        f = fc.get(tid, {})
        if "revenue_lkr" not in f:
            return None
        t0 = pd.Timestamp(f["t0"])
        return sum(ts.integrate(t0, f["revenue_lkr"], s, e) for s, e in ts.merge(wins))

    def rev_or_proxy(tid: str, wins: list[Win]) -> tuple[float, bool]:
        r = revenue(tid, wins)
        if r is not None:
            return r, True
        return ts.hours_of(wins) * float(towers.loc[tid, "subscribers"]) * SETTINGS.lkr_per_sub_hour, False

    # 1) own down windows (towers that lose mains and outlive their battery)
    own: dict[str, Win | None] = {}
    for tid, a in aff.items():
        s, e = pd.Timestamp(a["cut_start"]), pd.Timestamp(a["cut_end"])
        fail = s + bat[tid]["backup_h"] * H
        own[tid] = (fail, e) if fail < e else None

    # 2) hub propagation: a fed tower is down whenever its hub is down (even with mains)
    fed_by: dict[str, list[str]] = {}
    victims = set(aff)
    for hub, w in own.items():
        kids = imp.get(hub, {}).get("downstream_towers") or []
        if w and kids:
            fed_by[hub] = kids
            victims |= set(kids)

    def windows(tid: str, own_map: dict[str, Win | None]) -> list[Win]:
        hub = towers.loc[tid, "parent_hub"]
        return [w for w in (own_map.get(tid), own_map.get(hub) if hub else None) if w]

    def hub_extra(hub: str, w: Win | None) -> float:
        """Revenue of fed towers lost because the hub is down in window w."""
        if not w:
            return 0.0
        return sum(rev_or_proxy(k, [w])[0] for k in fed_by.get(hub, []))

    rows = []
    for tid in sorted(victims):
        tw = towers.loc[tid]
        wins = windows(tid, own)
        reasons = (["BATTERY_SHORTFALL"] if own.get(tid) else []) + \
                  ([f"HUB_DOWN:{tw.parent_hub}"] if tw.parent_hub and own.get(tw.parent_hub) else [])
        i = imp.get(tid, {})
        b = bat.get(tid, {})
        a = aff.get(tid, {})
        own_rev, from_model = rev_or_proxy(tid, wins)
        downstream_rev = hub_extra(tid, own.get(tid))
        crit = bool(tw.critical_site) or bool(i.get("critical_downstream"))
        down_h = ts.hours_of(wins)
        priority = own_rev + downstream_rev + (SETTINGS.critical_bonus_lkr if crit and down_h > 0 else 0)
        first_fail = min((w[0] for w in wins), default=None)
        f = fc.get(tid, {})
        users = None
        if "active_users" in f and wins:
            users = int(max(ts.value_at(pd.Timestamp(f["t0"]), f["active_users"], s) for s, _ in wins))
        if down_h <= 0:
            rag = "GREEN"
        elif (tw.is_hub and fed_by.get(tid)) or crit or own_rev + downstream_rev >= SETTINGS.red_revenue_lkr:
            rag = "RED"
        else:
            rag = "AMBER"
        rows.append({
            "tower_id": tid, "name": tw["name"], "lat": float(tw.lat), "lon": float(tw.lon),
            "subscribers": int(tw.subscribers), "peak_active_users_down": users,
            "is_hub": bool(tw.is_hub), "parent_hub": tw.parent_hub,
            "downstream_count": len(i.get("downstream_towers", [])), "downstream_subs": i.get("downstream_subs", 0),
            "critical_site": tw.critical_site, "impact_score": i.get("impact_score", float(tw.subscribers)),
            "in_cut_area": tid in aff, "area": a.get("area", "outside cut (hub-fed)"),
            "outage_ids": a.get("outage_ids", []),
            "cut_start": a.get("cut_start"), "cut_end": a.get("cut_end"), "cut_hours": a.get("cut_hours", 0),
            "backup_h": b.get("backup_h"), "backup_h_flat": b.get("backup_h_flat"),
            "genset_h": b.get("genset_h", 0.0), "unplanned": a.get("unplanned", False),
            "load_source": b.get("load_source"), "health": b.get("health"),
            "battery_flags": b.get("flags", []), "confidence": b.get("confidence"),
            "shortfall_h": round(max(0.0, a.get("cut_hours", 0) - b.get("backup_h", 0)), 2) if tid in aff else 0.0,
            "predicted_fail_at": first_fail.isoformat() if first_fail is not None else None,
            "lead_time_h": round((first_fail - now) / H, 2) if first_fail is not None else None,
            "down_hours": down_h, "reasons": reasons,
            "revenue_at_risk_lkr": round(own_rev, 0), "downstream_revenue_lkr": round(downstream_rev, 0),
            "revenue_source": "model" if from_model else "proxy",
            "risk": round(priority, 0), "rag": rag, "actions": [],
        })

    plan = sorted(rows, key=lambda r: (-r["risk"], r["tower_id"]))
    by_id = {r["tower_id"]: r for r in plan}
    residual_own: dict[str, Win | None] = dict(own)

    gens = ds.generators()

    # 2b) site genset nearly empty: a fuel top-up from the nearest depot is cheaper than a mobile generator
    refuelled = set()
    depots = gens[["depot", "lat", "lon"]].drop_duplicates("depot")
    for r in plan:
        tid = r["tower_id"]
        b = bat.get(tid, {})
        if "GENSET_FUEL_LOW" not in b.get("flags", []) or not own.get(tid):
            continue
        dry = pd.Timestamp(aff[tid]["cut_start"]) + b["genset_h"] * H
        arrive, km, depot = min((_eta(d, r["lat"], r["lon"], now) + (d.depot,) for _, d in depots.iterrows()),
                                key=lambda x: x[0])
        if arrive <= own[tid][0]:                  # fuel arrives before the tower would fail
            residual_own[tid] = None
            refuelled.add(tid)
            r["actions"].append(f"REFUEL SITE GENSET from {depot} ({km} km, ETA {arrive:%H:%M}; "
                                f"tank runs dry {dry:%H:%M})")
        else:
            r["actions"].append(f"SITE GENSET runs dry {dry:%H:%M}; refuel arrives too late ({arrive:%H:%M})")

    # 3) generator dispatch: highest priority first; pick the generator that saves the most LKR.
    #    Generators that would save less than SK_MIN_DISPATCH_LKR stay in reserve for unplanned cuts.
    free = gens[gens.status == "AVAILABLE"].copy()
    dispatch = []
    for r in plan:
        tid = r["tower_id"]
        if free.empty:
            break
        if not own.get(tid) or tid in refuelled:
            continue
        fail, end = own[tid]
        best = None
        for gi, g in free.iterrows():
            arrive, km = _eta(g, r["lat"], r["lon"], now)
            runtime = gen_runtime_h(g)
            dry_at = arrive + runtime * H if runtime is not None else None
            # without a refuel the generator only covers until its tank is empty
            cover_end = end if SETTINGS.assume_refuel or dry_at is None else min(end, dry_at)
            covered = (max(arrive, fail), cover_end)
            if covered[0] >= covered[1]:
                continue
            saved = rev_or_proxy(tid, [covered])[0] + hub_extra(tid, covered)
            if best is None or saved > best[0]:
                best = (saved, gi, arrive, km, runtime, dry_at)
        if not best or best[0] < SETTINGS.min_dispatch_lkr:
            continue
        saved, gi, arrive, km, runtime, dry_at = best
        g = free.loc[gi]
        free = free.drop(gi)
        before = arrive <= fail
        needs_refuel = dry_at is not None and dry_at < end
        gaps = [] if before else [(fail, arrive)]
        if needs_refuel and not SETTINGS.assume_refuel:
            gaps.append((dry_at, end))
        residual_own[tid] = ts.merge(gaps)[0] if gaps else None
        dispatch.append({"generator_id": g.generator_id, "depot": g.depot, "kva": int(g.kva),
                         "tower_id": tid, "rag": r["rag"], "distance_km": km,
                         "depart_by": now.isoformat(), "eta": arrive.floor("min").isoformat(),
                         "tower_fails_at": fail.isoformat(), "arrives_before_failure": before,
                         "down_hours_saved": round((end - max(arrive, fail)) / H, 2),
                         "revenue_saved_lkr": round(saved, 0),
                         "fuel_runtime_h": runtime, "fuel_empty_at": dry_at.floor("min").isoformat() if dry_at else None,
                         "refuel_by": (dry_at - SETTINGS.refuel_margin_h * H).floor("min").isoformat()
                         if needs_refuel else None})
        r["actions"].append(f"DISPATCH {g.generator_id} from {g.depot} ({km} km, ETA {arrive:%H:%M}"
                            f"{'' if before else ', AFTER failure'}; saves {lkr(saved)})")
        if needs_refuel:
            r["actions"].append(f"REFUEL {g.generator_id} by {dry_at - SETTINGS.refuel_margin_h * H:%H:%M} "
                                f"(fuel lasts {runtime} h, cut ends ~{end:%H:%M})")

    # 4) power-save mode where no generator: re-simulate the battery at reduced forecast load
    factor = 1 - SETTINGS.capacity_reduction_load_cut
    for r in plan:
        tid = r["tower_id"]
        if not own.get(tid) or tid in refuelled or any(x.startswith("DISPATCH") for x in r["actions"]):
            continue
        b, a = bat[tid], aff[tid]
        s, e = pd.Timestamp(a["cut_start"]), pd.Timestamp(a["cut_end"])
        f = fc.get(tid, {})
        gh = b.get("genset_h", 0.0)
        if b.get("load_source") == "forecast":
            new_backup = gh + ts.drain_hours(b["energy_wh"], pd.Timestamp(f["t0"]), f["load_w"], s + gh * H,
                                             load_factor=factor)
        else:
            new_backup = gh + b.get("battery_h", b["backup_h"]) / factor
        gain = round(min(new_backup, r["cut_hours"]) - b["backup_h"], 2)
        if gain > 0.1:
            new_fail = s + new_backup * H
            residual_own[tid] = (new_fail, e) if new_fail < e else None
            r["actions"].append(f"POWER_SAVE at cut start: +{gain} h backup"
                                f"{' (closes gap)' if residual_own[tid] is None else ''}")

    # 5) remaining down time per tower after actions = own residual + hub residual
    for r in plan:
        tid, hub = r["tower_id"], r["parent_hub"]
        res = windows(tid, residual_own)
        r["residual_down_h"] = ts.hours_of(res)
        r["residual_revenue_lkr"] = round(rev_or_proxy(tid, res)[0], 0)
        if hub and own.get(hub):
            if residual_own.get(hub) is None:
                r["actions"].append(f"HUB {hub} protected" + (" (own battery still short)"
                                                             if residual_own.get(tid) else ""))
            else:
                r["actions"].append(f"DEPENDS ON HUB {hub}: prioritise hub")

    # 6) neighbour cover: nearest tower that stays up
    down_ids = {r["tower_id"] for r in plan if r["residual_down_h"] > 0}
    alive = towers[~towers.index.isin(down_ids)]
    for r in plan:
        if r["residual_down_h"] <= 0:
            continue
        d = alive.apply(lambda x: haversine_km(r["lat"], r["lon"], x.lat, x.lon), axis=1)
        d = d[d.index != r["tower_id"]]
        if len(d) and d.min() <= SETTINGS.neighbour_radius_km:
            r["actions"].append(f"NEIGHBOUR_COVER by {d.idxmin()} ({d.min():.1f} km): raise power / adjust tilt")

    for r in plan:
        r["rag_after_actions"] = "GREEN" if r["residual_down_h"] <= 0 else r["rag"]
        if not r["actions"] and r["rag"] == "GREEN":
            r["actions"].append("MONITOR")

    # 7) battery replacement list, ranked by revenue at risk x weakness
    repl = []
    for b in state.get("battery", []):
        if b["flags"]:
            p = by_id.get(b["tower_id"], {})
            weakness = 1.0 if b["health"] is None else 1 - b["health"]
            value = p.get("revenue_at_risk_lkr", 0) + p.get("downstream_revenue_lkr", 0)
            repl.append({"tower_id": b["tower_id"], "flags": b["flags"], "battery_ah": b["battery_ah"],
                         "health": b["health"], "prior_health": b["prior_health"], "backup_h": b["backup_h"],
                         "revenue_at_risk_lkr": value, "priority": round(value * weakness, 0)})
    repl.sort(key=lambda x: (-x["priority"], x["tower_id"]))
    return {"plan": plan, "dispatch": dispatch, "battery_replacements": repl}


def _template_summary(plan: list[dict], dispatch: list[dict], repl: list[dict], outages: list[dict]) -> str:
    red = [p for p in plan if p["rag"] == "RED"]
    amber = [p for p in plan if p["rag"] == "AMBER"]
    green = [p for p in plan if p["rag"] == "GREEN"]
    lead = [p["lead_time_h"] for p in plan if p["lead_time_h"] is not None and p["lead_time_h"] > 0]
    past = sum(1 for p in plan if p["lead_time_h"] is not None and p["lead_time_h"] <= 0)
    before = sum(p["revenue_at_risk_lkr"] for p in plan)
    after = sum(p["residual_revenue_lkr"] for p in plan)
    lines = [
        f"{len(outages)} power cuts in {SETTINGS.region_name}; {len(plan)} towers in scope: "
        f"{len(red)} RED, {len(amber)} AMBER, {len(green)} GREEN.",
        (f"Next predicted tower failure in {min(lead):.1f} h" if lead else "No future failures predicted")
        + (f" ({past} already past battery)." if past else "."),
        f"Revenue at risk {lkr(before)}; after the recommended actions {lkr(after)} "
        f"({(1 - after / before) * 100:.0f}% protected)." if before else "No revenue at risk.",
        f"{len(dispatch)} generators dispatched, saving {lkr(sum(d['revenue_saved_lkr'] for d in dispatch))}"
        + (f"; {sum(1 for d in dispatch if d['refuel_by'])} need a refuel before the cut ends." if any(
            d['refuel_by'] for d in dispatch) else "."),
    ]
    hubs = [p for p in red if p["is_hub"] and p["downstream_count"]]
    if hubs:
        lines.append("Hub priority: " + ", ".join(f"{h['tower_id']} feeds {h['downstream_count']} sites"
                                                  for h in hubs[:5]) + ".")
    crit = [p for p in plan if p["critical_site"] and p["down_hours"] > 0]
    if crit:
        lines.append("Critical sites at risk: " + ", ".join(f"{c['tower_id']} ({c['critical_site']})"
                                                           for c in crit) + ".")
    if repl:
        lines.append(f"{len(repl)} batteries flagged for replacement; top: " +
                     ", ".join(r["tower_id"] for r in repl[:5]) + ".")
    return " ".join(lines)


def planner_agent(state: SKState) -> dict:
    res = build_plan(state)
    facts = _template_summary(res["plan"], res["dispatch"], res["battery_replacements"], state.get("outages", []))
    summary = facts
    if llm.available():
        top = [{k: p[k] for k in ("tower_id", "rag", "down_hours", "predicted_fail_at", "revenue_at_risk_lkr",
                                  "actions", "critical_site")} for p in res["plan"][:10]]
        txt = llm.chat("You are a NOC shift lead at a Sri Lankan mobile operator. Write a 6-8 line briefing for "
                       "engineers: what will fail, when, revenue at risk, what to approve first. Use only the "
                       "given facts; do not invent numbers.", f"Facts: {facts}\nTop towers: {top}", max_tokens=500)
        summary = txt or facts
    red = sum(1 for p in res["plan"] if p["rag"] == "RED")
    src = {p["revenue_source"] for p in res["plan"]}
    return {**res, "summary": summary,
            "log": [f"[Planner] {len(res['plan'])} towers ranked by revenue at risk ({'/'.join(sorted(src))}) — "
                    f"{red} RED, {len(res['dispatch'])} generator dispatches, "
                    f"{len(res['battery_replacements'])} battery replacements"]}
