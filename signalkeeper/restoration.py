"""How long will an unplanned power cut last? Learned from the tower's own mains-failure history.

Uses every past MAINS_FAILURE episode (fail -> restore). For a cut that has already lasted `elapsed` hours,
only past episodes that also lasted longer than `elapsed` are used (conditional estimate), so the estimate
keeps moving as the cut drags on and each 15-minute re-run gets a fresh, realistic end time.

Planning value = P75 (cautious); P50 and P90 are reported for context.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import datasource as ds

MIN_EPISODES = 8


def _durations(tower_ids: list[str] | None = None) -> np.ndarray:
    al = ds.alarms().dropna(subset=["mains_fail_ts", "mains_restore_ts"])
    if tower_ids is not None:
        al = al[al.tower_id.isin(tower_ids)]
    return ((al.mains_restore_ts - al.mains_fail_ts).dt.total_seconds() / 3600).to_numpy()


def estimate(tower_ids: list[str], elapsed_h: float, as_of: pd.Timestamp | None = None) -> dict:
    """Remaining-duration estimate for a cut hitting `tower_ids` that started `elapsed_h` hours ago."""
    scope = "local"
    d = _durations(tower_ids)
    d = d[d > elapsed_h]
    if len(d) < MIN_EPISODES:                      # too little local history -> whole network
        scope = "network"
        d = _durations()
        d = d[d > elapsed_h]
    if len(d) == 0:                                # longer than anything seen before
        return {"p50_h": elapsed_h + 1, "p75_h": elapsed_h + 2, "p90_h": elapsed_h + 4,
                "episodes": 0, "scope": "none"}
    p50, p75, p90 = np.percentile(d, [50, 75, 90])
    return {"p50_h": round(float(p50), 2), "p75_h": round(float(p75), 2), "p90_h": round(float(p90), 2),
            "episodes": int(len(d)), "scope": scope}
