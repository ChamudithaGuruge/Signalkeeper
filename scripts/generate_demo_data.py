"""Generate a realistic synthetic dataset for the Colombo-south pilot region.

Creates in data/:
  areas.geojson        Voronoi area polygons around real town centroids
  area_aliases.csv     English / Sinhala / Tamil names + common misspellings
  towers.csv           160 towers with battery, load, subscribers, hub topology, critical POIs
  alarms.csv           1 year of MAINS_FAILURE episodes; hidden "true" battery health drives them
  generators.csv       mobile generator fleet
  sample_ceb_schedule.csv / sample_ceb_notice.txt   demo inputs
  _truth_battery_health.csv  hidden ground truth (only used to simulate post-event actuals)

Run:  python scripts/generate_demo_data.py --seed 7
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint, Point, box
from shapely.ops import voronoi_diagram

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from signalkeeper.geo import haversine_km  # noqa: E402

AREAS = {  # name: (lat, lon, [aliases])
    "Dehiwala":      (6.8511, 79.8656, ["දෙහිවල", "தெஹிவளை", "Dehiwela", "Dehiwala-Mount Lavinia"]),
    "Mount Lavinia": (6.8320, 79.8653, ["ගල්කිස්ස", "Galkissa", "Mt Lavinia", "Mt. Lavinia"]),
    "Ratmalana":     (6.8195, 79.8800, ["රත්මලාන", "Rathmalana"]),
    "Moratuwa":      (6.7730, 79.8816, ["මොරටුව", "மொரட்டுவை", "Moratuwe"]),
    "Nugegoda":      (6.8649, 79.8997, ["නුගේගොඩ", "நுகேகொட", "Nugegoda town", "Nugegoda Town"]),
    "Kotte":         (6.8868, 79.9187, ["කෝට්ටේ", "Sri Jayawardenepura Kotte", "Sri Jayewardenepura Kotte", "Kotte town"]),
    "Battaramulla":  (6.8990, 79.9430, ["බත්තරමුල්ල", "Battramulla"]),
    "Malabe":        (6.9061, 79.9696, ["මාලබේ", "Malambe"]),
    "Kaduwela":      (6.9330, 79.9850, ["කඩුවෙල", "Kaduwala"]),
    "Athurugiriya":  (6.8790, 79.9890, ["අතුරුගිරිය", "Aturugiriya"]),
    "Boralesgamuwa": (6.8410, 79.9010, ["බොරලැස්ගමුව", "Boralasgamuwa", "Bolgoda side Boralesgamuwa"]),
    "Maharagama":    (6.8480, 79.9265, ["මහරගම", "மஹரகம", "Mahargama", "Maharagama town"]),
    "Pannipitiya":   (6.8466, 79.9490, ["පන්නිපිටිය", "Panipitiya", "Pannipitiya road"]),
    "Kottawa":       (6.8412, 79.9654, ["කොට්ටාව", "Kotawa", "Makumbura"]),
    "Homagama":      (6.8441, 80.0033, ["හෝමාගම", "Homagma", "Godagama"]),
    "Piliyandala":   (6.8018, 79.9227, ["පිළියන්දල", "Piliyandela", "Piliyandala town"]),
    "Kesbewa":       (6.7953, 79.9500, ["කැස්බෑව", "Kesbawa", "Kesbewa feeder"]),
}
BBOX = (79.85, 6.76, 80.03, 6.95)  # lon_min, lat_min, lon_max, lat_max
CRITICAL = ["Hospital", "Hospital", "Hospital", "Police", "Disaster Management Centre",
            "Water pumping station", "Hospital", "Fire station", "Hospital", "Water pumping station"]


def build_areas() -> gpd.GeoDataFrame:
    pts = MultiPoint([Point(lon, lat) for lat, lon, _ in AREAS.values()])
    frame = box(*BBOX)
    cells = voronoi_diagram(pts, envelope=frame)
    rows = []
    for name, (lat, lon, _) in AREAS.items():
        p = Point(lon, lat)
        cell = next(c for c in cells.geoms if c.contains(p))
        rows.append({"area_name": name, "geometry": cell.intersection(frame)})
    return gpd.GeoDataFrame(rows, crs=4326)


def build_towers(rng: np.random.Generator, areas: gpd.GeoDataFrame, n: int = 160) -> pd.DataFrame:
    lon = rng.uniform(BBOX[0] + 0.005, BBOX[2] - 0.005, n)
    lat = rng.uniform(BBOX[1] + 0.005, BBOX[3] - 0.005, n)
    df = pd.DataFrame({"tower_id": [f"CMB{1000 + i}" for i in range(n)], "lat": lat.round(5), "lon": lon.round(5)})
    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=4326)
    df["area"] = gpd.sjoin(pts, areas, predicate="within", how="left")["area_name"].values
    df["name"] = df["area"].fillna("Site") + "_" + df["tower_id"].str[-3:]

    # one hub per area = tower closest to the area centroid
    hubs = set()
    for name, (alat, alon, _) in AREAS.items():
        sub = df[df.area == name]
        if len(sub):
            d = sub.apply(lambda r: haversine_km(r.lat, r.lon, alat, alon), axis=1)
            hubs.add(sub.loc[d.idxmin(), "tower_id"])
    df["is_hub"] = df.tower_id.isin(hubs)

    hub_df = df[df.is_hub]
    parents = []
    for _, r in df.iterrows():
        if r.is_hub or rng.random() < 0.3:          # 30 % of sites are fibre-fed (no hub dependency)
            parents.append(None)
            continue
        d = hub_df.apply(lambda h: haversine_km(r.lat, r.lon, h.lat, h.lon), axis=1)
        parents.append(hub_df.loc[d.idxmin(), "tower_id"] if d.min() <= 4.5 else None)
    df["parent_hub"] = parents

    df["battery_ah"] = rng.choice([150, 200, 300, 400, 600], n, p=[.1, .25, .3, .2, .15])
    df.loc[rng.random(n) < 0.08, "battery_ah"] = 0                       # no battery bank
    years = rng.integers(2018, 2026, n)
    months = rng.integers(1, 13, n)
    df["battery_install_date"] = [f"{y}-{m:02d}-01" for y, m in zip(years, months)]
    df["load_w"] = rng.integers(1000, 3000, n) + df.is_hub * 600
    df["subscribers"] = rng.integers(800, 9000, n) + df.is_hub * 4000
    df["critical_site"] = ""
    crit_idx = rng.choice(df.index[~df.is_hub], len(CRITICAL), replace=False)
    df.loc[crit_idx, "critical_site"] = CRITICAL
    return df


def true_health(rng, df: pd.DataFrame, today: datetime) -> pd.Series:
    age = (today - pd.to_datetime(df.battery_install_date)).dt.days / 365.25
    h = (1 - 0.08 * age).clip(lower=0.2) * rng.uniform(0.6, 1.15, len(df))
    h[rng.random(len(df)) < 0.06] = 0.03                                     # dead banks the inventory doesn't know about
    return h.clip(0.03, 1.0).round(3)


def backup_hours(ah, load_w, health):
    return np.where(ah > 0, ah * 48 * 0.8 * health / load_w, 0.05)


def build_alarms(rng, df: pd.DataFrame, health: pd.Series, today: datetime) -> pd.DataFrame:
    rows = []
    bh = backup_hours(df.battery_ah.values, df.load_w.values, health.values)
    for i, r in df.iterrows():
        for k in range(rng.poisson(3)):
            start = today - timedelta(days=float(rng.uniform(5, 365)), hours=float(rng.uniform(0, 24)))
            dur = float(np.clip(rng.exponential(2.5), 0.2, 8))
            down = None
            if dur > bh[i]:
                down = start + timedelta(hours=float(bh[i] * rng.normal(1, 0.08)))
            rows.append({"event_id": f"{r.tower_id}_E{k}", "tower_id": r.tower_id,
                         "mains_fail_ts": start.strftime("%Y-%m-%d %H:%M"),
                         "site_down_ts": down.strftime("%Y-%m-%d %H:%M") if down else "",
                         "mains_restore_ts": (start + timedelta(hours=dur)).strftime("%Y-%m-%d %H:%M")})
    return pd.DataFrame(rows)


def build_generators() -> pd.DataFrame:
    depots = [("Nugegoda depot", 6.8700, 79.8890), ("Homagama depot", 6.8420, 79.9980),
              ("Moratuwa depot", 6.7800, 79.8850), ("Kaduwela depot", 6.9300, 79.9800)]
    rows = []
    for j, (dep, lat, lon) in enumerate(depots):
        for k in range(2):
            rows.append({"generator_id": f"GEN-{j + 1}{k + 1}", "depot": dep, "lat": lat, "lon": lon,
                         "kva": 20 if k == 0 else 30, "status": "AVAILABLE",
                         "tank_l": 90 if k == 0 else 120,
                         "fuel_l": [15, 110, 35, 120, 85, 40, 90, 60][2 * j + k],   # current level from telemetry
                         "burn_lph": 3.2 if k == 0 else 4.6})                       # litres/hour at site load
    rows[3]["status"] = "DEPLOYED"
    return pd.DataFrame(rows)


def build_site_gensets(seed: int, towers: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Fixed diesel generators at some sites (auto-start on mains failure) with the latest fuel reading."""
    rng = np.random.default_rng(seed + 200)
    hubs = towers[towers.is_hub].tower_id.tolist()
    others = towers[~towers.is_hub].tower_id.tolist()
    picked = list(rng.choice(hubs, 8, replace=False)) + list(rng.choice(others, 6, replace=False))
    rows = []
    for i, tid in enumerate(picked):
        tank = 200.0
        fuel = float(rng.choice([6, 12, 25, 60, 110, 160])) if i % 4 else float(rng.uniform(4, 9))  # some nearly empty
        rows.append({"tower_id": tid, "tank_l": tank, "fuel_l": round(fuel, 1),
                     "burn_lph": round(float(rng.uniform(1.8, 3.0)), 2),
                     "last_reading_ts": (as_of - timedelta(hours=float(rng.uniform(0.2, 3)))).strftime("%Y-%m-%d %H:%M")})
    return pd.DataFrame(rows)


def build_live_alarms(towers: pd.DataFrame) -> pd.DataFrame:
    """Unplanned cut: MAINS_FAILURE alarms in Moratuwa + Ratmalana with no CEB notice."""
    hit = towers[towers.area.isin(["Moratuwa", "Ratmalana"])].tower_id.tolist()
    rows = [{"tower_id": t, "alarm": "MAINS_FAILURE",
             "raised_ts": f"2026-11-04 06:{20 + (i % 3) * 5:02d}"} for i, t in enumerate(hit)]
    return pd.DataFrame(rows)


SCHEDULE = [
    ("Maharagama, High Level Rd from Wijerama Jn to Delkanda Jn, Pannipitiya Rd (portion) and by roads",
     "2026-11-04 08:00", "2026-11-04 17:00", "scheduled"),
    ("Kotawa town, Makumbura and surrounding areas", "2026-11-04 09:00", "2026-11-04 15:00", "scheduled"),
    ("Piliyandela, Kesbewa feeder", "2026-11-04 08:30", "2026-11-04 13:30", "scheduled"),
    ("නුගේගොඩ නගරය සහ ආශ්‍රිත ප්‍රදේශ", "2026-11-04 10:00", "2026-11-04 14:00", "scheduled"),
    ("Homagama - Godagama area", "2026-11-04 13:00", "2026-11-04 17:00", "scheduled"),
    ("Dehiwela (storm damage, restoration time not known)", "2026-11-04 06:40", "", "live"),
]

NOTICE = """EDL Power Interruption Notice
Due to essential maintenance, power supply will be interrupted as follows.
2026-11-04 08:00 to 17:00 : Maharagama, High Level Rd from Wijerama Jn to Delkanda Jn and by roads
2026-11-04 09:00 - 15:00 : Kotawa town, Makumbura
2026-11-04 08.30 to 13.30 : Piliyandela, Kesbewa feeder
2026-11-04 10:00 - 14:00 : නුගේගොඩ නගරය සහ ආශ්‍රිත ප්‍රදේශ
Consumers are requested to bear with the inconvenience.
"""


# Hourly traffic shape (0-1) for two area types; index = hour of day
_RESIDENTIAL = np.array([.20, .12, .08, .06, .06, .10, .25, .45, .55, .50, .48, .50,
                         .55, .52, .50, .55, .62, .72, .85, .97, 1.0, .92, .70, .40])
_COMMERCIAL = np.array([.10, .06, .05, .05, .05, .08, .20, .50, .80, .95, 1.0, .98,
                        .92, .96, .98, .95, .85, .70, .55, .45, .38, .30, .22, .15])


def build_forecasts(seed: int, towers: pd.DataFrame, start: datetime, hours: int = 120):
    """Dummy outputs of the two on-prem models.

    tower_load_forecast.csv     <- usage time-series model : hourly DC load (W) + active users per tower
    tower_revenue_forecast.csv  <- revenue-drop model      : LKR lost for each hour the tower is off air
    A separate RNG keeps the original demo data unchanged.
    """
    rng = np.random.default_rng(seed + 100)
    ts = pd.date_range(start, periods=hours, freq="h")
    hod = ts.hour.values
    weekend = (ts.dayofweek.values >= 5)
    load_rows, rev_rows = [], []
    for _, t in towers.iterrows():
        shape = _COMMERCIAL if rng.random() < 0.4 else _RESIDENTIAL
        traffic = shape[hod] * np.where(weekend, 0.85, 1.0) * rng.normal(1, 0.06, hours)
        traffic = traffic.clip(0.03, 1.2)
        # DC load = fixed base (rectifiers, cooling, transmission) + traffic-dependent radio load
        load_w = t.load_w * (0.70 + 0.45 * traffic)
        active = t.subscribers * (0.04 + 0.32 * traffic)
        # revenue model: voice + data + VAS lost per off-air hour, minus traffic absorbed by neighbours
        arpu_hour = rng.uniform(2.5, 6.0)                           # LKR per active user-hour
        absorbed = 0.35 if t.is_hub else rng.uniform(0.15, 0.45)
        rev = active * arpu_hour * (1 - absorbed) * rng.normal(1, 0.05, hours)
        if t.critical_site:
            rev *= 1.15
        for i in range(hours):
            load_rows.append((t.tower_id, ts[i], round(float(load_w[i]), 1), int(active[i])))
            rev_rows.append((t.tower_id, ts[i], round(float(max(rev[i], 0)), 2)))
    meta = {"model_version": "dummy-v1", "generated_at": "2026-11-04 00:30"}   # daily run, overwritten each night
    load = pd.DataFrame(load_rows, columns=["tower_id", "forecast_hour", "load_w", "active_users"]).assign(**meta)
    rev = pd.DataFrame(rev_rows, columns=["tower_id", "forecast_hour", "revenue_loss_lkr"]).assign(**meta)
    return load, rev


def main(seed: int, out: Path) -> None:
    rng = np.random.default_rng(seed)
    today = datetime(2026, 11, 3)
    out.mkdir(parents=True, exist_ok=True)

    areas = build_areas()
    areas.to_file(out / "areas.geojson", driver="GeoJSON")

    alias_rows = [{"alias": n, "area": n} for n in AREAS]
    alias_rows += [{"alias": a, "area": n} for n, (_, _, al) in AREAS.items() for a in al]
    pd.DataFrame(alias_rows).to_csv(out / "area_aliases.csv", index=False)

    towers = build_towers(rng, areas)
    health = true_health(rng, towers, today)
    towers.drop(columns=["area"]).to_csv(out / "towers.csv", index=False)
    pd.DataFrame({"tower_id": towers.tower_id, "true_health": health}).to_csv(out / "_truth_battery_health.csv", index=False)
    build_alarms(rng, towers, health, today).to_csv(out / "alarms.csv", index=False)
    build_generators().to_csv(out / "generators.csv", index=False)
    pd.DataFrame(SCHEDULE, columns=["area_text", "start", "end", "kind"]).to_csv(out / "sample_ceb_schedule.csv", index=False)
    (out / "sample_ceb_notice.txt").write_text(NOTICE, encoding="utf-8")
    build_site_gensets(seed, towers, datetime(2026, 11, 4, 6, 0)).to_csv(out / "site_gensets.csv", index=False)
    build_live_alarms(towers).to_csv(out / "sample_live_alarms.csv", index=False)
    load_fc, rev_fc = build_forecasts(seed, towers, today)
    load_fc.to_csv(out / "tower_load_forecast.csv", index=False, date_format="%Y-%m-%d %H:%M")
    rev_fc.to_csv(out / "tower_revenue_forecast.csv", index=False, date_format="%Y-%m-%d %H:%M")
    print(f"Demo data written to {out}: {len(towers)} towers, {towers.is_hub.sum()} hubs, "
          f"{len(load_fc):,} hourly load forecasts, {len(rev_fc):,} hourly revenue forecasts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    main(a.seed, a.out)
