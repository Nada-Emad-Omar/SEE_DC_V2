# SEE DC — Portable Digital Twin (`SEE_DC_App`)

A 100% self-contained, single-folder Data Center Digital Twin dashboard built with **Streamlit + Apache ECharts**, ready to copy or zip and run on any Windows, macOS, or Linux device.

## Instant Launch (Any Device)

### Windows
Double-click **`run.bat`** (or run `.\run.bat` in terminal).

### macOS / Linux
```bash
chmod +x run.sh
./run.sh
```
The launcher automatically sets up `.venv` (using `uv` if available, or `python -m venv`), installs dependencies, creates `.env` from `.env.example`, and opens **`http://127.0.0.1:8501`**.

---

## Features
1. **Offline Test Set Explorer:**
   - View **Overall Test Set** (`3,375` rows / `281.17 h`), **By Month** (`2021-09`, `2022-01`, `2022-02`, `2022-06`), or **By Day** (any available day in the selected month).
   - Evaluates the frozen **A1 Split RL (16+2) + 3-step Safety Shield + Physics Simulator v2** (`+11.55%` simulated cooling saving) and **Model 3 Task 2 (`CatBoost_Residual`)** cooling-plant anomaly detector.
   - Interactive charts for Cooling Power, Daily Savings, Thermal Envelope (`32.0 °C` ASHRAE A1 limit), CRAC/Chiller setpoints, Anomaly scores, and CSV export.
2. **Live Database Stream:**
   - **Live Supabase DB:** Read-only connection to Supabase PostgreSQL (`DATABASE_URL` in `.env` or pasted in the UI) with `@st.fragment` auto-refresh (`2s` / `5s` / `10s` / `30s`).
   - **Demo Live Replay (Offline):** Built-in live-ticking replay stream so you can test live streaming immediately without database credentials.
3. **How to Stream & Docs:**
   - End-to-end architecture diagram (`Gateway -> MQTT -> mqtt_subscriber.py -> Supabase PostgreSQL -> AI Pipeline -> Streamlit`) and model reference.
