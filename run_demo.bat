@echo off
REM SignalKeeper demo: data, tests, scheduled cut, unplanned cut, fleet check, dashboard.
cd /d "%~dp0"
set "PY=C:\dev\signalkeeper\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment not found. Create it first:  py -m venv .venv  then install requirements.txt
  pause
  exit /b 1
)
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if not exist outputs mkdir outputs

echo ===== 1/6 Generating demo data =====
"%PY%" scripts\generate_demo_data.py || goto :fail

echo.
echo ===== 2/6 Running tests =====
"%PY%" -m pytest -q -p no:cacheprovider -W ignore || goto :fail

echo.
echo ===== 3/6 Scheduled cuts (CEB schedule)  -^> outputs\demo_scheduled.txt =====
"%PY%" -W ignore run_cli.py --schedule data\sample_ceb_schedule.csv --as-of "2026-11-04 07:00" --approve --approver "Demo Engineer" > outputs\demo_scheduled.txt 2>&1
type outputs\demo_scheduled.txt

echo.
echo ===== 4/6 Unplanned cut (live MAINS_FAILURE alarms)  -^> outputs\demo_unplanned.txt =====
"%PY%" -W ignore run_cli.py --live-alarms data\sample_live_alarms.csv --as-of "2026-11-04 07:00" --approve --approver "Demo Engineer" > outputs\demo_unplanned.txt 2>&1
type outputs\demo_unplanned.txt

echo.
echo ===== 5/6 Proactive fleet battery check  -^> outputs\demo_fleet.txt =====
"%PY%" -W ignore run_fleet_check.py --as-of "2026-11-04 07:00" > outputs\demo_fleet.txt 2>&1
type outputs\demo_fleet.txt

echo.
echo ===== 6/6 Starting dashboard at http://localhost:8501  (close its window to stop) =====
start "SignalKeeper dashboard" "%PY%" -m streamlit run app.py --server.headless true --server.port 8501
echo Done. Open http://localhost:8501 in your browser.
pause
exit /b 0

:fail
echo Step failed - see the error above.
pause
exit /b 1
