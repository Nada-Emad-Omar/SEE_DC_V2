"""How to Stream Live from DB, Share This Folder, and AI Model Reference."""

from __future__ import annotations

import streamlit as st

st.title("How to stream live & project guide", anchor=False)
st.caption("Everything needed to run this portable folder on any device and connect a live PostgreSQL / Supabase stream.")

with st.card("1. Live streaming dataflow architecture", icon=":material/account_tree:"):
    st.mermaid_chart(
        """
        flowchart LR
            GW["Gateway / Scenario Generator"] -->|MQTT dc/gateway/tick| MQ["HiveMQ WSS / Mosquitto"]
            MQ --> SUB["mqtt_subscriber.py"]
            SUB -->|Atomic Upserts| DB[("Supabase PostgreSQL")]
            DB --> AI["AI Pipeline: M1 + M3 + Split RL"]
            AI --> DB
            DB -->|Read-Only @st.fragment| APP["SEE DC Streamlit App"]
        """,
        alt="End-to-end live telemetry streaming architecture from MQTT gateway to Supabase PostgreSQL and Streamlit",
    )

c1, c2 = st.columns(2)
with c1.card("2. Stream live: MQTT → DB → AI → Dashboard", icon=":material/database:"):
    st.markdown(
        """
        1. Open `.env` in `SEE_DC_App` (created automatically on first launch from `.env.example`).
        2. Set your Supabase `DATABASE_URL` and MQTT credentials (`MQTT_HOST`, `MQTT_USERNAME`, `MQTT_PASSWORD`, or `MQTT_BROKER_PROFILE=local`).
        3. Start the **full live pipeline** in one click:
           - **Windows:** Double-click `run_live_pipeline.bat`
           - **macOS / Linux:** Run `./run_live_pipeline.sh`
           This launches:
           - `backend/mqtt_subscriber.py` (MQTT → Supabase DB)
           - `pipeline/orchestrator.py --poll` (DB → Model 1 + Model 3 + Split RL → DB)
           - `mqtt/publisher.py` (streams ticks over MQTT)
        4. Open **Live DB Stream** in this app to watch live updates via `@st.fragment(run_every=...)`.
        """
    )

with c2.card("3. Run on any device (1-folder portable)", icon=":material/folder_zip:"):
    st.markdown(
        """
        Zip or copy the entire `SEE_DC_App` folder to any Windows, macOS, or Linux machine:
        - **Windows:** Double-click `run.bat`
        - **macOS / Linux:** Run `chmod +x run.sh && ./run.sh`

        The launcher automatically creates `.venv` (using `uv` if installed, or `python -m venv`), installs dependencies, initializes `.env`, and opens **`http://127.0.0.1:8501`**.
        """
    )

with st.card("4. Bundled AI models & constraints", icon=":material/psychology:"):
    st.markdown(
        """
        | Component | Algorithm / Version | Purpose & Hard Constraints |
        |---|---|---|
        | **Split RL (16+2) + Safety Shield** | `pol_split_a1_32c_fc4` (Active A1) | 16 CRAC + 2 Chilled-Water actions · Fan ≥ 45% · Free cooling ≤ 4/6 (`CDZ5–6 = 0`) · Max rack ≤ `32.0 °C` · `11.55%` simulated saving over 281.17 h |
        | **Model 1 — Hotspot Detection** | `model1_lgbm_mono_perunit_v1` | Monotone LightGBM `+15 min` & `+60 min` server inlet temperature forecaster (`≥ 27.0 °C` WARN, `≥ 30.0 °C` CRIT) |
        | **Model 3 — Anomaly Detection** | `model3_final_dual_task` | Task 1: `Ensemble_PCA_Context` (servers) · Task 2: `CatBoost_Residual` (cooling plant power residual) |
        """
    )
