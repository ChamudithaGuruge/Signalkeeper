"""Helpers for hourly forecast series stored in state as {"t0": iso, "values": [...]} (one value per hour)."""
from __future__ import annotations

import math

import pandas as pd

H = pd.Timedelta(hours=1)


def value_at(t0: pd.Timestamp, values: list[float], t: pd.Timestamp) -> float:
    """Value of the hour containing t. Before/after the forecast, the first/last value is used."""
    i = math.floor((t - t0) / H)
    return float(values[min(max(i, 0), len(values) - 1)])


def integrate(t0: pd.Timestamp, values: list[float], s: pd.Timestamp, e: pd.Timestamp) -> float:
    """Sum of an hourly rate over [s, e), counting partial hours pro rata (e.g. LKR lost per off-air hour)."""
    total, t = 0.0, s
    while t < e:
        nxt = min(t.floor("h") + H, e)
        total += value_at(t0, values, t) * ((nxt - t) / H)
        t = nxt
    return total


def drain_hours(energy_wh: float, t0: pd.Timestamp, load_w: list[float], start: pd.Timestamp,
                load_factor: float = 1.0, max_h: float = 72) -> float:
    """Hours a battery with `energy_wh` usable energy lasts from `start` when the load follows the forecast."""
    if energy_wh <= 0:
        return 0.0
    t, left = start, energy_wh
    stop = start + max_h * H
    while t < stop:
        nxt = t.floor("h") + H
        load = max(value_at(t0, load_w, t) * load_factor, 1.0)
        need = load * ((nxt - t) / H)
        if need >= left:
            return round((t - start) / H + left / load, 2)
        left -= need
        t = nxt
    return float(max_h)


def merge(wins: list[tuple[pd.Timestamp, pd.Timestamp]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    out: list[list[pd.Timestamp]] = []
    for s, e in sorted(w for w in wins if w and w[1] > w[0]):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def hours_of(wins) -> float:
    return round(sum((e - s) / H for s, e in merge(wins)), 2)
