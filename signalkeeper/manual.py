"""Sudden power cuts typed in by the NOC (phone call from EDL, field report, social media).

Turns "Dehiwela, Ratmalana since 14:10" style input into the same rows a live MAINS_FAILURE alarm feed
produces, so the reactive agents treat it exactly like an unplanned cut:
  places (any language / spelling) -> areas (alias + fuzzy match) -> towers in those areas (+ any towers picked).
If the restoration time is unknown, the Outage agent estimates it from the area's own cut history.
"""
from __future__ import annotations

import pandas as pd

from . import datasource as ds
from .agents.location import match_place, towers_in_areas
from .agents.outage import rule_places


def resolve_places(text: str) -> tuple[list[dict], list[str]]:
    """'Dehiwela, ගල්කිස්ස, Rathmalana' -> ([{raw, area, score, method}], [unmatched])."""
    aliases = ds.area_aliases()
    matched, unmatched = [], []
    for place in rule_places(text or ""):
        area, score, method = match_place(place, aliases)
        if area:
            matched.append({"raw": place, "area": area, "score": round(score), "method": method})
        else:
            unmatched.append(place)
    return matched, unmatched


def sudden_cut_rows(places_text: str, tower_ids: list[str] | None, start, end=None, note: str = "") -> dict:
    """Build live-alarm style rows for a typed sudden cut. Returns rows + what was matched (for preview)."""
    matched, unmatched = resolve_places(places_text)
    areas = sorted({m["area"] for m in matched})
    towers = set(tower_ids or [])
    if areas:
        towers |= set(towers_in_areas(areas).tower_id)
    start = pd.Timestamp(start)
    rows = [{"tower_id": t, "alarm": "MAINS_FAILURE", "raised_ts": start.isoformat(),
             "expected_end": pd.Timestamp(end).isoformat() if end is not None else None,
             "source": "manual", "note": note} for t in sorted(towers)]
    return {"rows": rows, "areas": areas, "matched": matched, "unmatched": unmatched, "towers": sorted(towers)}
