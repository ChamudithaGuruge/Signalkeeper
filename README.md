# SignalKeeper

AI agents that read electricity power-cut notices (CEB / EDL / LECO, Sri Lanka), find the mobile towers in the affected areas, predict which ones will run out of battery, and produce a ranked action plan. The plan covers generator dispatch, power-save mode, neighbour cover and battery replacement. Nothing is sent until an engineer approves it.

> **All data in this repo is synthetic.** It contains 160 made-up towers around Colombo South. It holds no real operator data.

---

## 1. Requirements

| | |
|---|---|
| Python | **3.10 – 3.13** recommended (3.14 also works) |
| OS | Windows 10/11, macOS, or Linux |
| Disk | ~600 MB for the virtual environment |
| Internet | Only for `pip install`. The app itself runs offline; only the map background needs internet. |
| LLM | **Not required.** Every step has a rule-based fallback. |

Check your Python:

```bash
python --version        # macOS / Linux: python3 --version   Windows: py --version
```

---

## 2. Setup (one time)

Unzip the project somewhere **outside** OneDrive, Dropbox or iCloud folders. Synced folders lock files and break installs.

### Windows (PowerShell)

```powershell
cd C:\dev\signalkeeper
py -m venv .venv
.\.venv\Scripts\Activate.ps1
# If you get "running scripts is disabled":
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   then run the line above again
python -m pip install --upgrade pip
python -m pip install --timeout 120 --retries 10 -r requirements.txt
```

### macOS / Linux

```bash
cd ~/signalkeeper
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --timeout 120 --retries 10 -r requirements.txt
```

When the environment is active, the prompt starts with `(.venv)`. **Activate it again in every new terminal** before running anything below.

---

## 3. Run

Run each command on its own line from the project folder:

```bash
python scripts/generate_demo_data.py      # creates demo data in data/
python -m pytest -q                       # expect: 25 passed
python run_cli.py --schedule data/sample_ceb_schedule.csv --as-of "2026-11-04 07:00" --approve --approver "Your Name"
python -m streamlit run app.py            # dashboard
```

On Windows you can type `\` instead of `/` in paths; both work.

### Dashboard
1. A browser opens at **http://localhost:8501**. If it doesn't, open that link yourself.
2. Keep **Sample CEB schedule (CSV)** selected and click **▶ Run agents**.
3. Look over the map, KPIs and tabs.
4. Enter an approver name and click **Approve & dispatch**. Tickets are written to `outputs/`.
5. Optional: open **After the power cut** → **Evaluate & update battery history** to see the learning loop.

> Start the dashboard with `python -m streamlit run app.py`. It doesn't work with `python app.py` or an editor's ▶ Run button.

### Three ways to run it

| Mode | Trigger | Command |
|---|---|---|
| **Scheduled cuts** (reactive) | CEB/EDL schedule or notice | `python run_cli.py --schedule data/sample_ceb_schedule.csv --as-of "2026-11-04 07:00"` |
| **Sudden cut typed by the NOC** (reactive) | Phone call or field report | Dashboard → Power-cut input → **Type a sudden cut**: places in any language and/or towers, start time, optional restoration time |
| **Unplanned cuts** (reactive) | Open `MAINS_FAILURE` alarms with no notice. Re-run every 10–15 min | `python run_cli.py --live-alarms data/sample_live_alarms.csv --as-of "2026-11-04 07:00"` |
| **Fleet battery health** (proactive) | Daily, after the forecast models refresh | `python run_fleet_check.py --as-of "2026-11-04 07:00"` |

In the dashboard, choose these with **Mode** and **Power-cut input** in the sidebar. On Windows, `run_demo.bat` runs all three and then opens the dashboard.

### Command-line options

```bash
python run_cli.py --notice data/sample_ceb_notice.txt --as-of "2026-11-04 07:00"            # free-text notice; no --approve = reject
python run_cli.py --schedule data/sample_ceb_schedule.csv --approve --towers CMB1082,CMB1085  # approve only some towers
```

---

## 4. Using your own inputs

**Power-cut schedule CSV** (columns):

```csv
area_text,start,end,kind
"Maharagama, High Level Rd and by roads",2026-11-04 08:00,2026-11-04 17:00,scheduled
"Dehiwela (storm damage)",2026-11-04 06:40,,live
```

Leave `end` empty for a live fault; it is then assumed to last 4 h (`SK_LIVE_DEFAULT_H`). Upload the file in the dashboard via **Upload CSV**, or pass `--schedule your.csv`.

**Free-text notice**: lines like `2026-11-04 08:30 to 13:30 : Piliyandela, Kesbewa`. English, Sinhala and Tamil place names are recognised through `data/area_aliases.csv`.

---

## 5. Optional: connect an LLM

Any OpenAI-compatible server works: vLLM, Ollama, LM Studio and similar. Example with Ollama:

```bash
ollama pull qwen2.5:7b-instruct
# Windows PowerShell
$env:SK_LLM_BASE_URL="http://localhost:11434/v1"; $env:SK_LLM_MODEL="qwen2.5:7b-instruct"
# macOS / Linux
export SK_LLM_BASE_URL=http://localhost:11434/v1 SK_LLM_MODEL=qwen2.5:7b-instruct
```

With these set, the LLM parses messy notices, resolves place names that the rules can't match, and writes the NOC summary. The sidebar shows `LLM: on-prem <model>` when it's active. See `.env.example` for every setting.

---

## 6. Forecast models (usage + revenue drop)

SignalKeeper uses the output of two models. The repo ships **dummy outputs**, created by `generate_demo_data.py`:

| File / table | Model | Columns |
|---|---|---|
| `data/tower_load_forecast.csv` | Tower usage time series | `tower_id, forecast_hour, load_w, active_users` |
| `data/tower_revenue_forecast.csv` | Revenue drop | `tower_id, forecast_hour, revenue_loss_lkr` (LKR lost per off-air hour) |

What they change:
- **Battery:** drains hour by hour on the forecast load instead of one flat average. Peak hours empty a battery faster.
- **Planner:** ranks by **LKR at risk**. A hub also carries the revenue of every tower it takes down. Each generator goes where it saves the most LKR.

To use real models, either set `SK_LOAD_FORECAST_URL` / `SK_REVENUE_MODEL_URL` to their REST endpoints, or set `SK_DATA_BACKEND=impala` and write to the tables in `sql/hive_queries.sql`. The REST contract is in `signalkeeper/models.py`. If a model is missing or down, the run still completes using flat load and a subscriber-based estimate.

Priority knobs: `SK_RED_REVENUE_LKR` (Red threshold, default 75,000) and `SK_CRITICAL_BONUS_LKR` (extra weight for hospitals and other critical sites, default 250,000; set to 0 to rank by revenue only).

## 7. Unplanned cuts, generators and proactive replacement

**Unplanned cuts.** Live `MAINS_FAILURE` alarms are grouped by area into unplanned cuts. The end time comes from the tower's own mains-failure history, using only past cuts that already lasted as long as this one. The estimate therefore moves later as a cut drags on, and each 15-minute re-run uses it. The planning end is P75; P50 and P90 are shown too. Battery drain starts at the time the alarm was raised.

**Daily forecasts.** The Forecast agent reads whatever model run is latest. If the newest `generated_at` is older than `SK_FORECAST_MAX_AGE_H` (default 36 h), the log and dashboard warn that the daily model job may have failed.

**Generator backup time.**
- *Site gensets* (`data/site_gensets.csv`: fuel litres, litres/hour, last reading) run first; the battery takes over when the fuel runs out. If a site's tank runs dry before the cut ends and a fuel top-up from the nearest depot can arrive in time, the plan refuels it instead of sending a mobile generator.
- *Mobile generators* (`fuel_l`, `burn_lph` in `generators.csv`) report fuel runtime, the time the tank empties, and a **refuel-by** time (1 h margin). A generator that would save less than `SK_MIN_DISPATCH_LKR` (default 2,000) stays in reserve for unplanned cuts.

**Proactive fleet check** (`signalkeeper/fleet.py`). For every tower it calculates:
- worst-case backup at the worst hour of the next 24 h (genset + battery on the usage forecast)
- how often the tower loses mains and how long local cuts last
- the chance a cut outlasts the backup
- expected off-air hours and LKR lost per year
- a battery size that covers the local P90 cut, with its cost and payback

Tiers:
- **REPLACE_NOW:** no usable battery, or health below 0.4, on an exposed tower.
- **PLAN:** at least `SK_PLAN_OFFAIR_H` (default 2) expected off-air hours a year.
- **MONITOR:** everything else.

Output goes to `outputs/fleet_health_YYYYMMDD.csv`. Schedule it daily with Task Scheduler or cron (see the header of `run_fleet_check.py`). `SK_BATTERY_COST_LKR_PER_AH` (default 3,500) is an assumption; set it to your purchase price.

## 8. How it works

```
Supervisor ─► Outage ─► Location ─► Forecast ─► Battery ─► Impact ─► Planner ─► [engineer approval] ─► Alert
                                                              after the cut ─► Feedback (learns battery health)
```

| Agent | What it does |
|---|---|
| Supervisor (`graph.py`) | Routes between agents. Stops early if there are no cuts, no affected towers, everything is Green, or the plan is rejected. |
| Outage | Turns CSV rows or a free-text notice into clean time windows. |
| Location | Matches place names (exact → contained → fuzzy → LLM), then finds the towers in each area with a GeoPandas spatial join. |
| Forecast | Pulls hourly load / active users and LKR-per-hour forecasts for every tower in scope (cut areas, their hubs, towers fed by those hubs). |
| Battery | Usable energy = `Ah × 48 V × 0.8 × health`, drained hour by hour on the forecast load (flat load if no forecast). Health is estimated from battery age and corrected with past mains-failure alarms. |
| Impact | Own subscribers + subscribers of all towers fed through it (hubs) + a bonus for critical sites. |
| Outage (unplanned) | Live alarms → unplanned cuts per area, end time from `restoration.py`. |
| Planner | Revenue at risk per tower (+ fed towers for hubs), Red/Amber/Green, generator dispatch by LKR saved, power-save (battery re-simulated at 75 % load), neighbour cover, battery replacement list. |
| Approval | LangGraph `interrupt()`: the run pauses until a human approves. |
| Alert | Tickets, notifications and an audit log in `outputs/` (or webhooks via `SK_TICKET_WEBHOOK` / `SK_NOTIFY_WEBHOOK`). |
| Feedback | Compares predicted with actual failures and adds the events to history so the next run improves. |

### Project layout

```
app.py                  Streamlit dashboard
run_cli.py              command-line runner
signalkeeper/           graph, config, data access, LLM client, feedback
signalkeeper/agents/    one file per agent
scripts/                demo data generator
data/                   synthetic demo data (re-create with scripts/generate_demo_data.py)
sql/hive_queries.sql    template queries for an Impala/Hive backend (placeholder table names)
tests/                  pytest suite
```

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | Use `py`, or activate `.venv` first. |
| `streamlit` not recognised | Run `python -m streamlit run app.py` with `.venv` active. |
| `TypeError: argument of type 'NoneType'...` in app.py | You ran `python app.py`. Use `python -m streamlit run app.py`. |
| pip download keeps failing (often pyarrow) | Use another network, add `--proxy http://host:port`, or download the `.whl` manually and run `pip install file.whl`. |
| `WinError 32` file in use | The project is inside OneDrive or antivirus is scanning it. Move it to e.g. `C:\dev`. |
| pandas `circular import` error | Your global pandas is broken. Use the `.venv`, or run `pip install --force-reinstall pandas`. |
| Map background is blank | The base map needs internet. Towers and arcs still draw. |
| Port 8501 busy | `python -m streamlit run app.py --server.port 8502` |
