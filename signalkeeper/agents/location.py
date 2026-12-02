"""Location Agent: map CEB place names (English/Sinhala/Tamil, misspelt) to area polygons, then find towers inside.

Matching ladder: exact alias -> alias contained in text -> fuzzy (rapidfuzz) -> LLM pick-from-list.
"""
from __future__ import annotations

import unicodedata

import geopandas as gpd
import pandas as pd
from rapidfuzz import fuzz, process

from .. import datasource as ds
from .. import llm
from ..config import SETTINGS
from ..state import SKState


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", str(s)).strip().lower()


def match_place(place: str, aliases: pd.DataFrame) -> tuple[str | None, float, str]:
    lut = {_norm(a): ar for a, ar in zip(aliases.alias, aliases.area)}
    p = _norm(place)
    if not p:
        return None, 0, "empty"
    if p in lut:
        return lut[p], 100, "exact"
    # alias inside a longer phrase ("නුගේගොඩ නගරය", "Kotte town hall area")
    contained = [(a, ar) for a, ar in lut.items() if len(a) >= 4 and a in p]
    if contained:
        a, ar = max(contained, key=lambda x: len(x[0]))
        return ar, 95, "contains"
    hit = process.extractOne(p, list(lut), scorer=fuzz.WRatio, score_cutoff=SETTINGS.location_match_cutoff)
    if hit:
        return lut[hit[0]], float(hit[1]), "fuzzy"
    return None, 0, "none"


def _llm_resolve(places: list[str], areas: list[str]) -> dict[str, str]:
    if not places or not llm.available():
        return {}
    res = llm.chat_json(
        "You map Sri Lankan place names (any language/spelling, can be a village, road or landmark) to the "
        "administrative area that contains them. Use ONLY names from the allowed list, or null if unsure.",
        f"Allowed areas: {areas}\nPlaces: {places}\nReturn JSON object {{place: area_or_null}}.")
    return {k: v for k, v in (res or {}).items() if v in areas}


def towers_in_areas(area_names: list[str]) -> gpd.GeoDataFrame:
    t = ds.towers()
    pts = gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326)
    ar = ds.areas()
    polys = ar[ar["area_name"].isin(area_names)]
    return gpd.sjoin(pts, polys[["area_name", "geometry"]], predicate="within", how="inner")


def tower_areas(tower_ids: list[str]) -> dict[str, str]:
    t = ds.towers()
    t = t[t.tower_id.isin(tower_ids)]
    pts = gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326)
    j = gpd.sjoin(pts, ds.areas()[["area_name", "geometry"]], predicate="within", how="left")
    return dict(zip(j.tower_id, j["area_name"].fillna("unknown")))


def _longest_contiguous(windows: list[tuple[pd.Timestamp, pd.Timestamp]]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Merge overlapping/adjacent windows and return the longest contiguous one (what the battery must survive)."""
    windows = sorted(windows)
    merged = [list(windows[0])]
    for s, e in windows[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    s, e = max(merged, key=lambda w: w[1] - w[0])
    return s, e


def location_agent(state: SKState) -> dict:
    aliases = ds.area_aliases()
    area_list = sorted(ds.areas()["area_name"].unique())
    matches, unmatched = [], []

    for o in state.get("outages", []):
        if o.get("tower_ids"):                 # unplanned cut from live alarms: towers already known
            continue
        for place in o["places"] or [o["area_text"]]:
            area, score, method = match_place(place, aliases)
            if area:
                matches.append({"outage_id": o["outage_id"], "raw": place, "area": area,
                                "score": score, "method": method})
            else:
                unmatched.append((o["outage_id"], place))

    resolved = _llm_resolve([p for _, p in unmatched], area_list)
    still = []
    for oid, p in unmatched:
        if p in resolved:
            matches.append({"outage_id": oid, "raw": p, "area": resolved[p], "score": 80, "method": "llm"})
        else:
            still.append(p)

    out_by_id = {o["outage_id"]: o for o in state.get("outages", [])}
    area_to_outages: dict[str, set] = {}
    for m in matches:
        area_to_outages.setdefault(m["area"], set()).add(m["outage_id"])

    hit: dict[str, dict] = {}                  # tower_id -> {"area", "oids"}
    if area_to_outages:
        hits = towers_in_areas(list(area_to_outages))
        for tid, grp in hits.groupby("tower_id"):
            hit[tid] = {"area": grp["area_name"].iloc[0],
                        "oids": {oid for a in grp["area_name"] for oid in area_to_outages[a]}}
    direct = [o for o in state.get("outages", []) if o.get("tower_ids")]
    if direct:
        areas_of = tower_areas([t for o in direct for t in o["tower_ids"]])
        for o in direct:
            for tid in o["tower_ids"]:
                hit.setdefault(tid, {"area": areas_of.get(tid, "unknown"), "oids": set()})["oids"].add(o["outage_id"])

    affected = []
    for tid, h in sorted(hit.items()):
        oids = sorted(h["oids"])
        wins = [(pd.Timestamp(out_by_id[i]["start"]), pd.Timestamp(out_by_id[i]["end"])) for i in oids]
        s, e = _longest_contiguous(wins)
        affected.append({"tower_id": tid, "area": h["area"], "outage_ids": oids,
                         "unplanned": any(out_by_id[i].get("kind") == "unplanned" for i in oids),
                         "cut_start": s.isoformat(), "cut_end": e.isoformat(),
                         "cut_hours": round((e - s).total_seconds() / 3600, 2)})

    n_direct = sum(len(o["tower_ids"]) for o in direct)
    msg = (f"[Location] {len(matches)} place->area matches over {len(area_to_outages)} areas"
           f"{f', {n_direct} towers from live alarms' if direct else ''}; {len(affected)} towers affected; "
           f"unmatched: {still[:6]}{'...' if len(still) > 6 else ''}")
    return {"area_matches": matches, "unmatched_places": still, "affected_towers": affected, "log": [msg]}
