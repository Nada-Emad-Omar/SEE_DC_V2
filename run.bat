@echo off
setlocal
cd /d "%~dp0"

if not exist ".env" if exist ".env.example" copy /Y ".env.example" ".env" >nul

where uv >nul 2>nul
if %errorlevel%==0 (
    if not exist ".venv\Scripts\streamlit.exe" (
        echo [SEE DC] Setting up portable environment with uv...
        uv sync
        if errorlevel 1 exit /b 1
    )
    echo [SEE DC] Starting SEE DC Digital Twin on http://127.0.0.1:8501 ...
    ".venv\Scripts\streamlit.exe" run app.py --server.port 8501 --server.address 127.0.0.1
    exit /b %errorlevel%
)

if not exist ".venv\Scripts\streamlit.exe" (
    echo [SEE DC] Setting up portable environment with python venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Python 3.11+ or uv is required. Install Python or uv and re-run.
        pause
        exit /b 1
    )
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 exit /b 1
)

echo [SEE DC] Starting SEE DC Digital Twin on http://127.0.0.1:8501 ...
".venv\Scripts\streamlit.exe" run app.py --server.port 8501 --server.address 127.0.0.1
