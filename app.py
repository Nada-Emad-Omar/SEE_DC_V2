"""SEE DC — Portable Digital Twin Application (Streamlit).

Single-folder, cross-platform executable dashboard unifying:
  1. Offline Test Set Explorer (Overall / By Month / By Day + A1 Split RL 16+2 + Model 3)
  2. Live Database Stream (Read-only Supabase PostgreSQL + Demo Replay Streamer)
  3. Live Streaming Guide & AI Architecture
"""

from __future__ import annotations

import streamlit as st

from src.config.settings import POLICY_VERSION, get_env_database_url

st.set_page_config(
    page_title="SEE DC — Digital Twin",
    page_icon=":material/hub:",
    layout="wide",
)

test_page = st.Page(
    "app_pages/test_explorer.py",
    title="Test Set Explorer",
    icon=":material/analytics:",
    default=True,
)
live_page = st.Page(
    "app_pages/live_stream.py",
    title="Live DB Stream",
    icon=":material/sensors:",
)
guide_page = st.Page(
    "app_pages/how_to_stream.py",
    title="How to Stream & Docs",
    icon=":material/menu_book:",
)

pg = st.navigation([test_page, live_page, guide_page])

with st.sidebar:
    st.markdown("### :material/hub: SEE DC Digital Twin")
    st.caption("Marconi100 Cooling & Telemetry Platform")
    st.divider()
    st.caption(
        f"**Active RL Policy**  \n`{POLICY_VERSION}`  \n"
        "Fan min: `45%` · Free cooling: `<= 4/6`  \n"
        "ASHRAE A1 max rack: `32.0 °C`"
    )
    if get_env_database_url():
        st.success("DB URL detected in `.env`", icon=":material/check_circle:")
    else:
        st.info("Offline & Demo modes ready (no `.env` DB URL set)", icon=":material/info:")

pg.run()
