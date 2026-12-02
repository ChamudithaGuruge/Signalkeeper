"""SignalKeeper NOC dashboard (Streamlit).

  streamlit run app.py
"""
from __future__ import annotations

import uuid
from datetime import date, time
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from signalkeeper import datasource as ds
from signalkeeper import feedback, llm
from signalkeeper.config import SETTINGS
from signalkeeper.fleet import run_fleet_check, summary as fleet_summary
from signalkeeper.graph import Command, build_graph
from signalkeeper.manual import sudden_cut_rows

from streamlit.runtime.scriptrunner import get_script_run_ctx

if get_script_run_ctx() is None:          # started with "python app.py" instead of streamlit
    import sys
    sys.exit("Run the dashboard with:  python -m streamlit run app.py")

st.set_page_config(page_title="SignalKeeper", page_icon="📡", layout="wide")
RAG_RGB = {"RED": [220, 38, 38, 220], "AMBER": [245, 158, 11, 220], "GREEN": [22, 163, 74, 200]}
DATA = Path(SETTINGS.data_dir)


@st.cache_resource
def graph():
    return build_graph()


def cfg():
    return {"configurable": {"thread_id": st.session_state.thread_id}}


# ---------------------------------------------------------------- sidebar: inputs
st.sidebar.title("📡 SignalKeeper")
st.sidebar.caption(f"{SETTINGS.region_name} · LLM: {'on-prem ' + SETTINGS.llm_model if llm.available() else 'off (rules)'}")
mode = st.sidebar.radio("Mode", ["Power-cut response (reactive)", "Fleet battery health (proactive)"])
d = st.sidebar.date_input("As of date", date(2026, 11, 4))
t = st.sidebar.time_input("As of time", time(7, 0))
as_of = pd.Timestamp.combine(d, t)

# ================================================================ proactive mode
if mode.startswith("Fleet"):
    st.title("Fleet battery health — proactive replacements")
    st.caption("Run daily after the forecast models refresh (also: `python run_fleet_check.py`, schedulable).")
    if st.sidebar.button("▶ Run fleet check", type="primary", width="stretch") or "fleet" not in st.session_state:
        st.session_state.fleet = run_fleet_check(as_of)
    fl = st.session_state.fleet
    k = st.columns(5)
    k[0].metric("Towers checked", len(fl))
    k[1].metric("🔴 Replace now", int((fl.tier == "REPLACE_NOW").sum()))
    k[2].metric("🟠 Plan", int((fl.tier == "PLAN").sum()))
    k[3].metric("Expected off-air h / year", f"{fl.expected_offair_h_per_year.sum():,.0f}")
    k[4].metric("Expected loss / year", f"LKR {fl.expected_annual_loss_lkr.sum() / 1e6:.2f}M")
    st.info(fleet_summary(fl))
    tiers = st.multiselect("Tier", ["REPLACE_NOW", "PLAN", "MONITOR"], default=["REPLACE_NOW", "PLAN"])
    view = fl[fl.tier.isin(tiers)].copy()
    view["battery_flags"] = view.battery_flags.apply(lambda f: ", ".join(f) if isinstance(f, list) else f)
    st.subheader("Replacement priority")
    st.dataframe(view, hide_index=True, width="stretch", height=380)
    a, b = st.columns(2)
    with a:
        st.subheader("Least backup power (worst hour, next 24 h)")
        st.dataframe(fl.nsmallest(15, "worst_backup_h")[["tower_id", "battery_ah", "health", "site_genset_h",
                                                         "worst_backup_h", "worst_hour", "tier"]],
                     hide_index=True, width="stretch")
    with b:
        st.subheader("Worst-case backup across the fleet")
        st.bar_chart(pd.cut(fl.worst_backup_h, [-0.01, 1, 2, 3, 4, 6, 100],
                            labels=["<1 h", "1-2 h", "2-3 h", "3-4 h", "4-6 h", ">6 h"]).value_counts().sort_index())
    st.download_button("Download fleet check CSV", fl.to_csv(index=False).encode(),
                       f"fleet_health_{as_of:%Y%m%d}.csv", "text/csv")
    st.stop()

# ================================================================ reactive mode
src = st.sidebar.radio("Power-cut input", ["Sample CEB schedule (CSV)", "Type a sudden cut",
                                           "Live mains-failure alarms (unplanned)", "Upload CSV", "Paste notice text"])
schedule_rows, notice, live = [], "", []
if src == "Type a sudden cut":
    st.sidebar.caption("For a cut with no CEB/EDL notice (phone call, field report). Leave the end time blank "
                       "and it is estimated from the area's past cuts.")
    where = st.sidebar.text_input("Where? Areas or places, any language", "Dehiwela, Rathmalana",
                                  help="Comma separated, e.g. Dehiwela, ගල්කිස්ස, Kotawa")
    picked = st.sidebar.multiselect("…and/or specific towers", ds.towers().tower_id.tolist())
    sc1, sc2 = st.sidebar.columns(2)
    cut_d = sc1.date_input("Cut started", as_of.date(), key="cut_d")
    cut_t = sc2.time_input("at", (as_of - pd.Timedelta(minutes=30)).time(), key="cut_t")
    end_known = st.sidebar.checkbox("Restoration time is known")
    cut_end = None
    if end_known:
        ec1, ec2 = st.sidebar.columns(2)
        cut_end = pd.Timestamp.combine(ec1.date_input("Restored by", as_of.date(), key="end_d"),
                                       ec2.time_input("at", (as_of + pd.Timedelta(hours=3)).time(), key="end_t"))
    note = st.sidebar.text_input("Note (optional)", placeholder="e.g. storm damage, EDL hotline ref 1234")
    with_schedule = st.sidebar.checkbox("Also include today's CEB schedule", value=False)
    sudden = sudden_cut_rows(where, picked, pd.Timestamp.combine(cut_d, cut_t), cut_end, note)
    if sudden["matched"]:
        st.sidebar.success("Matched: " + ", ".join(f"{m['raw']} → {m['area']}" for m in sudden["matched"])
                           + f" · {len(sudden['towers'])} towers")
    elif picked:
        st.sidebar.info(f"{len(sudden['towers'])} towers selected")
    if sudden["unmatched"]:
        st.sidebar.warning(f"Not recognised: {', '.join(sudden['unmatched'])} "
                           "(add to data/area_aliases.csv or pick towers)")
    live = sudden["rows"]
    if with_schedule:
        schedule_rows = pd.read_csv(DATA / "sample_ceb_schedule.csv").fillna("").to_dict("records")
elif src.startswith("Live"):
    la = ds.live_alarms()
    st.sidebar.caption("Open MAINS_FAILURE alarms with no CEB/EDL notice. Re-run every 10-15 min: the end-time "
                       "estimate updates as the cut goes on.")
    st.sidebar.dataframe(la, hide_index=True, height=200)
    live = la.to_dict("records")
elif src == "Sample CEB schedule (CSV)":
    df_in = pd.read_csv(DATA / "sample_ceb_schedule.csv").fillna("")
    st.sidebar.dataframe(df_in, hide_index=True, height=200)
    schedule_rows = df_in.to_dict("records")
elif src == "Upload CSV":
    up = st.sidebar.file_uploader("CSV: area_text,start,end,kind", type="csv")
    if up:
        schedule_rows = pd.read_csv(up).fillna("").to_dict("records")
else:
    notice = st.sidebar.text_area("Notice (English / සිංහල / தமிழ்)",
                                  (DATA / "sample_ceb_notice.txt").read_text(encoding="utf-8"), height=220)

if st.sidebar.button("▶ Run agents", type="primary", width="stretch"):
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.final = None
    st.session_state.state = graph().invoke(
        {"as_of": as_of.isoformat(), "schedule_rows": schedule_rows, "notice_text": notice,
         "live_alarms": live, "log": []}, cfg())

state = st.session_state.get("state")
final = st.session_state.get("final")

st.title("SignalKeeper — keep towers on air through power cuts")
if not state:
    st.info("Load a CEB/EDL power-cut schedule, or choose **Type a sudden cut**, then press **Run agents**.")
    st.stop()

if "__interrupt__" not in state and not final:
    st.warning(f"Stopped: {state.get('stop_reason')}")
    st.code("\n".join(state.get("log", [])))
    st.stop()

plan = pd.DataFrame(state["plan"])
disp = pd.DataFrame(state["dispatch"])
repl = pd.DataFrame(state["battery_replacements"])

# ---------------------------------------------------------------- KPIs
leads = plan.lead_time_h.dropna()
already = int((leads <= 0).sum())
leads = leads[leads > 0]
rev_before = plan.revenue_at_risk_lkr.sum()
rev_after = plan.residual_revenue_lkr.sum()
c = st.columns(7)
c[0].metric("Towers in scope", len(plan))
c[1].metric("🔴 Red", int((plan.rag == "RED").sum()))
c[2].metric("🟠 Amber", int((plan.rag == "AMBER").sum()))
c[3].metric("🟢 Green", int((plan.rag == "GREEN").sum()))
c[4].metric("Next failure in", f"{leads.min():.1f} h" if len(leads) else "—",
            delta=f"{already} already past battery" if already else None, delta_color="inverse")
c[5].metric("Generators sent", len(disp))
c[6].metric("Revenue at risk", f"LKR {rev_before / 1e3:,.0f}k",
            delta=f"LKR {rev_after / 1e3:,.0f}k after actions", delta_color="off")
st.info(state["summary"])
for name, m in (state.get("forecast_meta") or {}).items():
    if m.get("stale"):
        st.warning(f"The {name} forecast is {m['age_h']} h old (generated {m['generated_at']}). "
                   "Check the daily model job; results use the last available run.")
for o in state.get("outages", []):
    if o.get("kind") == "unplanned":
        r = o["restoration"]
        if o.get("end_estimated"):
            st.warning(f"⚡ {o['area_text']}: running {o['elapsed_h']} h. Restoration estimate from cut history "
                       f"({r['episodes']} past cuts, {r['scope']}): P50 {r['p50_h']} h · planning P75 {r['p75_h']} h"
                       f" · P90 {r['p90_h']} h → planning end {pd.Timestamp(o['end']):%H:%M}")
        else:
            st.warning(f"⚡ {o['area_text']}: running {o['elapsed_h']} h, restoration given as "
                       f"{pd.Timestamp(o['end']):%H:%M} (history says P75 {r['p75_h']} h from the start)")

# ---------------------------------------------------------------- map
after = st.toggle("Show status after recommended actions", value=False)
col = "rag_after_actions" if after else "rag"
plan["color"] = plan[col].map(RAG_RGB)
plan["radius"] = 120 + ((plan.revenue_at_risk_lkr + plan.downstream_revenue_lkr).clip(upper=150_000) / 150_000) * 900
plan["actions_txt"] = plan.actions.apply(lambda a: "<br>".join(a))

towers_all = ds.towers()
pos = towers_all.set_index("tower_id")[["lat", "lon"]]
links = plan[plan.parent_hub.notna()].copy()
links = links[links.parent_hub.isin(pos.index)]
links["hub_lat"] = links.parent_hub.map(pos.lat)
links["hub_lon"] = links.parent_hub.map(pos.lon)

layers = [
    pdk.Layer("GeoJsonLayer", ds.areas().__geo_interface__, stroked=True, filled=True,
              get_fill_color=[100, 116, 139, 18], get_line_color=[100, 116, 139, 120], line_width_min_pixels=1),
    pdk.Layer("ScatterplotLayer", towers_all[~towers_all.tower_id.isin(plan.tower_id)],
              get_position="[lon, lat]", get_radius=70, get_fill_color=[148, 163, 184, 120]),
    pdk.Layer("LineLayer", links, get_source_position="[hub_lon, hub_lat]", get_target_position="[lon, lat]",
              get_color=[71, 85, 105, 140], get_width=1.5),
    pdk.Layer("ScatterplotLayer", plan, get_position="[lon, lat]", get_radius="radius", get_fill_color="color",
              pickable=True, stroked=True, get_line_color=[15, 23, 42], line_width_min_pixels=1),
]
if len(disp):
    gens = ds.generators().set_index("generator_id")
    disp["g_lat"] = disp.generator_id.map(gens.lat)
    disp["g_lon"] = disp.generator_id.map(gens.lon)
    disp = disp.merge(plan[["tower_id", "lat", "lon"]], on="tower_id")
    layers.append(pdk.Layer("ArcLayer", disp, get_source_position="[g_lon, g_lat]",
                            get_target_position="[lon, lat]", get_source_color=[37, 99, 235],
                            get_target_color=[220, 38, 38], get_width=3))
    layers.append(pdk.Layer("ScatterplotLayer", ds.generators(), get_position="[lon, lat]", get_radius=220,
                            get_fill_color=[37, 99, 235, 230]))

st.pydeck_chart(pdk.Deck(
    layers=layers, map_style="light",
    initial_view_state=pdk.ViewState(latitude=6.855, longitude=79.94, zoom=11.3),
    tooltip={"html": "<b>{tower_id}</b> {name} — <b>{" + col + "}</b><br/>cut {cut_hours} h · backup {backup_h} h"
                     " · down {down_hours} h<br/>revenue at risk LKR {revenue_at_risk_lkr} + fed towers LKR {downstream_revenue_lkr}"
                     "<br/>{critical_site}<hr/>{actions_txt}"}), height=520)
st.caption("Size = revenue at risk (own + fed towers) · lines = hub → fed tower · blue arcs = generator dispatch")

# ---------------------------------------------------------------- tabs
tab_plan, tab_gen, tab_fc, tab_bat, tab_in, tab_trace = st.tabs(
    ["Action plan", "Generator dispatch", "Forecasts", "Battery replacements", "Parsed outages", "Agent trace"])
with tab_plan:
    show = plan[["tower_id", "rag", "rag_after_actions", "area", "critical_site", "is_hub", "downstream_count",
                 "cut_hours", "genset_h", "backup_h_flat", "backup_h", "health", "down_hours", "lead_time_h",
                 "predicted_fail_at", "revenue_at_risk_lkr", "downstream_revenue_lkr", "residual_revenue_lkr",
                 "actions"]].copy()
    show["actions"] = show.actions.apply(" | ".join)
    st.dataframe(show, hide_index=True, width="stretch", height=420)
with tab_gen:
    st.dataframe(pd.DataFrame(state["dispatch"]), hide_index=True, width="stretch")
with tab_fc:
    fc = state.get("forecast", {})
    ids = [t for t in plan.tower_id if t in fc]
    if ids:
        tid = st.selectbox("Tower", ids)
        f = fc[tid]
        idx = pd.date_range(f["t0"], periods=len(f.get("load_w") or f.get("revenue_lkr")), freq="h")
        a, b = st.columns(2)
        if "load_w" in f:
            a.caption("Usage model: forecast DC load (W)")
            a.line_chart(pd.DataFrame({"load_w": f["load_w"]}, index=idx))
        if "revenue_lkr" in f:
            b.caption("Revenue-drop model: LKR lost per off-air hour")
            b.bar_chart(pd.DataFrame({"revenue_lkr": f["revenue_lkr"]}, index=idx))
        row = plan.set_index("tower_id").loc[tid]
        st.write(f"Battery lasts **{row.backup_h} h** on the forecast load "
                 f"(vs {row.backup_h_flat} h with a flat average) · cut {row.cut_start} → {row.cut_end}")
    else:
        st.info("No model forecasts available for this event; flat load and subscriber proxy were used.")
with tab_bat:
    st.dataframe(repl, hide_index=True, width="stretch")
with tab_in:
    st.dataframe(pd.DataFrame(state["outages"]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame(state["area_matches"]), hide_index=True, width="stretch")
    if state.get("unmatched_places"):
        st.warning(f"Unmatched place names (add to area_aliases.csv): {state['unmatched_places']}")
with tab_trace:
    st.code("\n".join((final or state).get("log", [])))

# ---------------------------------------------------------------- human approval
st.subheader("Engineer approval")
if final:
    st.success(f"{final.get('stop_reason')} — {len(final.get('tickets', []))} tickets created")
    if final.get("tickets"):
        st.dataframe(pd.DataFrame(final["tickets"])[["ticket_id", "priority", "tower_id", "predicted_fail_at",
                                                      "generator", "actions", "approved_by"]],
                     hide_index=True, width="stretch")
else:
    actionable = plan.loc[plan.rag != "GREEN", "tower_id"].tolist()
    with st.form("approve"):
        sel = st.multiselect("Towers to action", actionable, default=actionable)
        who = st.text_input("Approver (authorised engineer)")
        note = st.text_input("Note")
        a, r = st.columns(2)
        ok = a.form_submit_button("✅ Approve & dispatch", type="primary", width="stretch")
        no = r.form_submit_button("✖ Reject", width="stretch")
    if (ok or no) and not who:
        st.error("Enter the approver name.")
    elif ok or no:
        st.session_state.final = graph().invoke(
            Command(resume={"approved": bool(ok), "approver": who, "tower_ids": sel if ok else [], "note": note}), cfg())
        st.rerun()

# ---------------------------------------------------------------- learning loop
with st.expander("After the power cut: compare predicted vs actual and learn"):
    st.caption("Demo uses simulated actuals; in production this reads the OSS alarm episodes for the event window.")
    if st.button("Evaluate & update battery history"):
        actual = feedback.simulate_actuals(state["plan"])
        m = feedback.evaluate(state["plan"], actual)
        n = feedback.append_to_history(actual)
        st.json(m)
        st.success(f"{n} new mains-failure episodes added to history — next run uses them.")
