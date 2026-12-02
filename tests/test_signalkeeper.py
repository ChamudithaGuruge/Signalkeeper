import pandas as pd
import pytest

from signalkeeper import datasource as ds
from signalkeeper.agents.battery import backup_hours, learn_health
from signalkeeper.agents.location import _longest_contiguous, match_place
from signalkeeper.agents.outage import parse_notice_rules
from signalkeeper.graph import Command, build_graph

AS_OF = "2026-11-04T07:00"


@pytest.fixture(scope="module")
def schedule():
    return pd.read_csv(ds.SETTINGS.data_dir / "sample_ceb_schedule.csv").fillna("").to_dict("records")


@pytest.mark.parametrize("raw,area", [
    ("Kotawa", "Kottawa"), ("මහරගම", "Maharagama"), ("Piliyandela", "Piliyandala"),
    ("නුගේගොඩ නගරය", "Nugegoda"), ("Galkissa", "Mount Lavinia"), ("Pannipitiya Rd", "Pannipitiya"),
])
def test_place_matching(raw, area):
    assert match_place(raw, ds.area_aliases())[0] == area


def test_road_names_do_not_match():
    assert match_place("Wijerama Jn", ds.area_aliases())[0] is None


def test_notice_parser_handles_dot_times_and_dash():
    rows = parse_notice_rules("2026-11-04 08.30 to 13.30 : Piliyandela\n2026-11-04 22:00 - 02:00 : Kotawa")
    assert rows[0]["start"].hour == 8 and rows[0]["end"].minute == 30
    assert rows[1]["end"].day == 5                       # crosses midnight


def test_backup_formula():
    # 200 Ah * 48 V * 0.8 DoD * 0.5 health / 1920 W = 2.0 h
    assert backup_hours(200, 1920, 0.5) == 2.0
    assert backup_hours(0, 1920, 1.0) == 0.05


def test_health_learns_from_alarms():
    tw = pd.Series({"battery_ah": 200, "load_w": 1920, "battery_install_date": pd.Timestamp("2026-01-01")})
    ev = pd.DataFrame({"mains_fail_ts": pd.to_datetime(["2026-05-01 10:00", "2026-06-01 10:00"]),
                       "site_down_ts": pd.to_datetime(["2026-05-01 11:00", "2026-06-01 11:00"]),
                       "mains_restore_ts": pd.to_datetime(["2026-05-01 15:00", "2026-06-01 15:00"])})
    h = learn_health(tw, ev, pd.Timestamp(AS_OF))
    assert h["health"] < h["prior_health"]               # alarms show 1 h, not ~4 h
    assert "WORSE_THAN_RECORDS" in h["flags"]


def test_merge_windows():
    T = pd.Timestamp
    s, e = _longest_contiguous([(T("2026-11-04 08:00"), T("2026-11-04 12:00")),
                                (T("2026-11-04 11:00"), T("2026-11-04 15:00"))])
    assert (e - s) == pd.Timedelta(hours=7)


def test_end_to_end_with_approval(schedule):
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t1"}}
    s = g.invoke({"as_of": AS_OF, "schedule_rows": schedule, "log": []}, cfg)
    assert "__interrupt__" in s                          # paused for engineer
    assert "tickets" not in s                            # nothing sent before approval
    reds = [p["tower_id"] for p in s["plan"] if p["rag"] == "RED"]
    assert reds and s["plan"][0]["rag"] == "RED"         # highest risk first
    hub_kids = [p for p in s["plan"] if any(r.startswith("HUB_DOWN") for r in p["reasons"])]
    assert all(p["down_hours"] > 0 for p in hub_kids)
    out = g.invoke(Command(resume={"approved": True, "approver": "test", "tower_ids": reds[:3]}), cfg)
    assert len(out["tickets"]) == 3 and out["tickets"][0]["priority"] == "P1"


def test_rejection_sends_nothing(schedule):
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t2"}}
    g.invoke({"as_of": AS_OF, "schedule_rows": schedule, "log": []}, cfg)
    out = g.invoke(Command(resume={"approved": False, "approver": "test"}), cfg)
    assert "tickets" not in out and out["stop_reason"] == "Plan rejected by engineer."


def test_no_outage_stops_early():
    out = build_graph().invoke({"as_of": AS_OF, "schedule_rows": [], "log": []},
                               {"configurable": {"thread_id": "t3"}})
    assert out["stop_reason"].startswith("No active")


def test_llm_path_used_when_available(monkeypatch):
    from signalkeeper import llm
    from signalkeeper.agents import outage
    fake = [{"area_text": "Kotte hospital area", "places": ["Kotte"], "start": "2026-11-04 09:00",
             "end": "2026-11-04 12:00", "kind": "scheduled"}]
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: fake)
    out = outage.outage_agent({"as_of": AS_OF, "notice_text": "anything"})
    assert out["outages"][0]["places"] == ["Kotte"] and "LLM" in out["log"][0]


# ---------------------------------------------------------------- forecast models
from signalkeeper import timeseries as ts  # noqa: E402


def test_drain_follows_hourly_load():
    t0 = pd.Timestamp("2026-11-04 08:00")
    # 3000 Wh: 1000 W for 2 h uses 2000 Wh, then 2000 W -> 0.5 h more = 2.5 h
    assert ts.drain_hours(3000, t0, [1000, 1000, 2000, 2000], t0) == 2.5
    # starting mid-hour counts the partial hour
    assert ts.drain_hours(500, t0, [1000, 1000], t0 + pd.Timedelta(minutes=30)) == 0.5


def test_integrate_partial_hours():
    t0 = pd.Timestamp("2026-11-04 08:00")
    v = ts.integrate(t0, [100, 200, 300], pd.Timestamp("2026-11-04 08:30"), pd.Timestamp("2026-11-04 10:15"))
    assert v == 50 + 200 + 75


def test_forecasts_are_used(schedule):
    s = build_graph().invoke({"as_of": AS_OF, "schedule_rows": schedule, "log": []},
                             {"configurable": {"thread_id": "fc"}})
    assert any(l.startswith("[Forecast]") for l in s["log"])
    assert all(p["revenue_source"] == "model" for p in s["plan"])
    with_bat = [b for b in s["battery"] if b["battery_ah"] > 0]
    assert all(b["load_source"] == "forecast" for b in with_bat)
    no_bat = [b for b in s["battery"] if b["battery_ah"] == 0]
    assert all(b["health"] is None for b in no_bat)
    # every dispatch must save revenue and the after-action status must be consistent
    assert all(d["revenue_saved_lkr"] > 0 for d in s["dispatch"])
    assert all((p["rag_after_actions"] == "GREEN") == (p["residual_down_h"] == 0) for p in s["plan"])


def test_falls_back_without_models(schedule, monkeypatch):
    from signalkeeper import models
    monkeypatch.setattr(models, "_csv", lambda name: pd.DataFrame())
    s = build_graph().invoke({"as_of": AS_OF, "schedule_rows": schedule, "log": []},
                             {"configurable": {"thread_id": "nofc"}})
    assert all(p["revenue_source"] == "proxy" for p in s["plan"])
    assert "__interrupt__" in s


# ---------------------------------------------------------------- unplanned cuts, generators, fleet check
def test_unplanned_cut_from_live_alarms():
    al = ds.live_alarms().to_dict("records")
    s = build_graph().invoke({"as_of": AS_OF, "live_alarms": al, "log": []}, {"configurable": {"thread_id": "unp"}})
    unp = [o for o in s["outages"] if o["kind"] == "unplanned"]
    assert unp and all(o["end_estimated"] and pd.Timestamp(o["end"]) > pd.Timestamp(AS_OF) for o in unp)
    assert {a["tower_id"] for a in s["affected_towers"]} >= {a["tower_id"] for a in al}
    assert "__interrupt__" in s


def test_restoration_estimate_moves_with_elapsed_time():
    from signalkeeper import restoration
    ids = ds.live_alarms().tower_id.tolist()
    early, late = restoration.estimate(ids, 0.5), restoration.estimate(ids, 3.0)
    assert late["p75_h"] > early["p75_h"] and late["p75_h"] > 3.0


def test_generator_fuel_and_refuel(schedule):
    s = build_graph().invoke({"as_of": AS_OF, "schedule_rows": schedule, "log": []},
                             {"configurable": {"thread_id": "gen"}})
    d = {x["generator_id"]: x for x in s["dispatch"]}
    assert all(x["fuel_runtime_h"] is not None for x in d.values())
    low = d.get("GEN-11")                                   # 15 L at 3.2 L/h = 4.7 h
    assert low and low["refuel_by"] is not None
    assert all(x["revenue_saved_lkr"] >= 2000 for x in d.values())   # tiny savings keep generators in reserve


def test_site_genset_extends_backup_and_low_fuel_gets_refuel(schedule):
    s = build_graph().invoke({"as_of": AS_OF, "schedule_rows": schedule, "log": []},
                             {"configurable": {"thread_id": "gs"}})
    with_gs = [b for b in s["battery"] if b["genset_h"] > 0]
    assert with_gs and all(b["backup_h"] >= b["genset_h"] for b in with_gs)
    refuel = [p for p in s["plan"] if any(a.startswith("REFUEL SITE GENSET") for a in p["actions"])]
    assert refuel and all(p["rag_after_actions"] == "GREEN" for p in refuel)


def test_fleet_check_ranks_least_backup():
    from signalkeeper.fleet import run_fleet_check
    df = run_fleet_check(AS_OF)
    assert len(df) == len(ds.towers())
    assert set(df.tier) <= {"REPLACE_NOW", "PLAN", "MONITOR"}
    no_power = df[(df.battery_ah == 0) & (df.site_genset_h == 0)]
    assert (no_power.worst_backup_h == 0).all()
    assert df.worst_backup_h.min() == 0
    assert df.iloc[0].tier == "REPLACE_NOW"


def test_typed_sudden_cut():
    from signalkeeper.manual import sudden_cut_rows
    r = sudden_cut_rows("Dehiwela, ගල්කිස්ස, Galle Rd", ["CMB1082"], "2026-11-04 14:10", note="storm")
    assert {m["area"] for m in r["matched"]} == {"Dehiwala", "Mount Lavinia"} and "Galle" in r["unmatched"]
    assert "CMB1082" in r["towers"]
    s = build_graph().invoke({"as_of": "2026-11-04T14:40", "live_alarms": r["rows"], "log": []},
                             {"configurable": {"thread_id": "typed"}})
    assert all(o["source"] == "manual" and o["end_estimated"] for o in s["outages"])
    known = sudden_cut_rows("Kotawa", [], "2026-11-04 14:10", "2026-11-04 18:00")
    s2 = build_graph().invoke({"as_of": "2026-11-04T14:40", "live_alarms": known["rows"], "log": []},
                              {"configurable": {"thread_id": "typed2"}})
    assert s2["outages"][0]["end"].startswith("2026-11-04T18:00") and not s2["outages"][0]["end_estimated"]
