@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Run run.bat first to initialize .venv!
    pause
    exit /b 1
)

echo === Starting Full SEE DC Live Pipeline (MQTT -> DB -> AI -> DB) ===
echo Make sure .env has your DATABASE_URL and MQTT credentials!
echo.
start "SEE DC - 1. MQTT Subscriber (MQTT -> DB)" cmd /k "cd /d "%~dp0" && set PYTHONPATH=. && .venv\Scripts\python.exe backend\mqtt_subscriber.py"
timeout /t 3 /nobreak >nul
start "SEE DC - 2. AI Orchestrator (DB -> M1+M3+RL -> DB)" cmd /k "cd /d "%~dp0" && set PYTHONPATH=. && .venv\Scripts\python.exe pipeline\orchestrator.py --poll --interval 10 --scenario-id sim_1d_live_001"
timeout /t 3 /nobreak >nul
start "SEE DC - 3. MQTT Publisher (1-Day Live Scenario -> MQTT)" cmd /k "cd /d "%~dp0" && set PYTHONPATH=. && .venv\Scripts\python.exe mqtt\publisher.py --input scenario_generator\scenarios\sim_1d_live_001.jsonl.gz --interval 2.0"

echo [OK] All 3 pipeline workers launched in separate windows.
echo Now open the Streamlit app (run.bat) -> "Live DB Stream" to watch live updates!
pause
