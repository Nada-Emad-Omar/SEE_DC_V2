"""Live Operations Monitor — Read-Only Supabase PostgreSQL & 1-Day Demo Stream."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config.settings import get_env_database_url, is_valid_database_url
from src.data.test_loader import load_test_dataset
from src.database.client import fetch_live_snapshot
from src.pipeline_runner import get_pipeline_status, start_1day_live_pipeline, stop_1day_live_pipeline
from src.rl.a1_controller import evaluate_a1_on_frame


@st.cache_data
def _demo_stream_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_test_dataset()
    sub = df.iloc[:288].reset_index(drop=True)
    res = evaluate_a1_on_frame(sub)
    return sub, res["df"]


def _status_badge(max_temp: float | None, n_anomalies: int) -> str:
    if max_temp is not None and max_temp >= 32.0:
        return ":red-badge[:material/error: THERMAL ALERT]"
    if n_anomalies > 0 or (max_temp is not None and max_temp >= 27.0):
        return ":orange-badge[:material/warning: ELEVATED]"
    return ":green-badge[:material/check_circle: NOMINAL]"


st.title("Live operations monitor", anchor=False)
st.caption("Real-time telemetry, AI hotspot/anomaly alerts, and Split RL optimization from Supabase PostgreSQL or 1-day Demo Replay.")

with st.container(border=True):
    c_mode, c_rate, c_hist = st.columns([1.6, 1.0, 1.0], vertical_alignment="bottom")
    with c_mode:
        stream_src = st.segmented_control(
            "Stream source",
            ["Live Supabase DB", "Demo Live Replay (1-Day)"],
            default="Live Supabase DB" if get_env_database_url() else "Demo Live Replay (1-Day)",
            required=True,
            key="live_stream_src",
        )
    with c_rate:
        refresh_s = st.selectbox(
            "Auto-refresh interval",
            ["2s", "5s", "10s", "30s", "Off"],
            index=1,
            key="live_refresh_rate",
        )
    with c_hist:
        window_ticks = st.selectbox(
            "Trend window (ticks)",
            [24, 48, 72, 144],
            index=1,
            key="live_window_ticks",
        )

if stream_src == "Live Supabase DB":
    active_url = get_env_database_url()
    if not is_valid_database_url(active_url):
        st.warning(
            "No valid `DATABASE_URL` configured in `.env`. Add your Supabase PostgreSQL URI to `.env`, "
            "or switch to **Demo Live Replay (1-Day)** to preview live streaming offline.",
            title="Database connection required",
            icon=":material/database:",
        )
        st.stop()

    with st.card(
        "1-Day Live MQTT Pipeline Controller",
        icon=":material/play_circle:",
        caption="Stream sim_1d_live_001.jsonl.gz (288 ticks) over MQTT -> Supabase DB -> AI (M1 + M3 + Split RL) -> DB",
    ):
        p_status = get_pipeline_status()
        c_s1, c_s2, c_s3, c_btn1, c_btn2 = st.columns([1.0, 1.0, 1.0, 1.1, 1.1], vertical_alignment="center")
        c_s1.markdown(f"**Subscriber:** {':green-badge[RUNNING]' if p_status['subscriber'] else ':gray-badge[STOPPED]'}")
        c_s2.markdown(f"**AI Orchestrator:** {':green-badge[RUNNING]' if p_status['orchestrator'] else ':gray-badge[STOPPED]'}")
        c_s3.markdown(f"**MQTT Publisher:** {':green-badge[RUNNING]' if p_status['publisher'] else ':gray-badge[STOPPED]'}")
        with c_btn1:
            if st.button("Start 1-Day Stream", icon=":material/play_arrow:", type="primary", width="stretch"):
                start_1day_live_pipeline(interval_s=2.0, scenario_id="sim_1d_live_001")
                st.rerun()
        with c_btn2:
            if st.button("Stop Stream", icon=":material/stop:", width="stretch"):
                stop_1day_live_pipeline()
                st.rerun()

    @st.fragment(run_every=None if refresh_s == "Off" else refresh_s)
    def _live_db_fragment() -> None:
        try:
            snap = fetch_live_snapshot(active_url, history_ticks=int(window_ticks))
        except Exception as exc:
            st.error(f"Database query failed: {exc}", title="Connection error", icon=":material/error:")
            return

        if snap.get("empty"):
            st.warning(
                "Connected to PostgreSQL, but `public.facility_telemetry` has no rows yet. "
                "Run `run_live_pipeline.bat` (or `run_live_pipeline.sh`) to stream the 1-day scenario.",
                icon=":material/hourglass_empty:",
            )
            return

        fac = snap["fac"].iloc[0]
        srv, crac, chw = snap["srv"], snap["crac"], snap["chw"]
        hs, anom, rl, proc = snap["hs"], snap["anom"], snap["rl"], snap["proc"]

        max_srv_t = float(srv["ipmi_ambient"].max()) if not srv.empty else None
        n_anom_active = len(anom) if not anom.empty else 0
        badge = _status_badge(max_srv_t, n_anom_active)
        pue_val = float(fac["logics_pue_calc"]) if pd.notna(fac["logics_pue_calc"]) else None

        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**Status:** {badge}")
            st.caption(
                f"Latest tick: `{snap['latest_ts']}`  ·  Scenario: `{fac['scenario_id']}`  ·  "
                f"Polled: `{pd.Timestamp.now(tz='UTC').strftime('%H:%M:%S UTC')}`"
            )

        # KPI Row with sparklines
        tr = snap["trend"].copy()
        tr["Time"] = pd.to_datetime(tr["ts"], utc=True).dt.strftime("%H:%M")
        spark_it = tr["logics_tot_ict_kw"].dropna().round(1).tolist()
        spark_cool = tr["logics_cooling_power_kw"].dropna().round(1).tolist()

        with st.container(horizontal=True):
            st.metric(
                "Facility power",
                f"{fac['logics_tot_kw']:.1f} kW" if pd.notna(fac["logics_tot_kw"]) else "—",
                f"PUE {pue_val:.2f}" if pue_val is not None else None,
                delta_color="off",
                border=True,
            )
            st.metric(
                "IT load",
                f"{fac['logics_tot_ict_kw']:.1f} kW" if pd.notna(fac["logics_tot_ict_kw"]) else "—",
                border=True,
                chart_data=spark_it,
                chart_type="line",
            )
            st.metric(
                "Cooling power",
                f"{fac['logics_cooling_power_kw']:.1f} kW" if pd.notna(fac["logics_cooling_power_kw"]) else "—",
                border=True,
                chart_data=spark_cool,
                chart_type="line",
            )
            st.metric(
                "Max server temp",
                f"{max_srv_t:.1f} °C" if max_srv_t is not None else "—",
                "Limit 32.0 °C",
                delta_color="off",
                border=True,
            )
            if not rl.empty:
                sav_pct = float(rl["saving_pct_step"].iloc[0])
                sav_kwh = float(rl["saved_cooling_kwh"].iloc[0])
                st.metric(
                    "Latest RL saving",
                    f"{sav_pct:.2f}%",
                    f"{sav_kwh:+.2f} kWh/step",
                    border=True,
                )
            else:
                st.metric("Latest RL saving", "—", border=True)

        # Row 1: Facility Trend & RL Optimization
        c_left, c_right = st.columns(2)
        with c_left.card("Facility power trend", icon=":material/show_chart:", caption=f"Last {len(tr)} ticks (IT load vs cooling power)"):
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": 50, "right": 16, "top": 36, "bottom": 30},
                    "dataset": {"source": tr[["Time", "logics_tot_ict_kw", "logics_cooling_power_kw"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "kW"},
                    "series": [
                        {"type": "line", "name": "IT Load (kW)", "showSymbol": False, "itemStyle": {"color": "#2563EB"}, "encode": {"x": "Time", "y": "logics_tot_ict_kw"}},
                        {"type": "line", "name": "Cooling (kW)", "showSymbol": False, "itemStyle": {"color": "#D97706"}, "encode": {"x": "Time", "y": "logics_cooling_power_kw"}},
                    ],
                },
                height=300,
                alt="Live IT load and cooling power over recent ticks",
            )

        rl_tr = snap["rl_trend"].copy()
        with c_right.card("RL cooling optimization", icon=":material/bolt:", caption="Baseline vs A1 Split RL cooling power"):
            if rl_tr.empty:
                st.info("No `rl_decisions` rows yet for this stream.")
            else:
                rl_tr["Time"] = pd.to_datetime(rl_tr["ts"], utc=True).dt.strftime("%H:%M")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": 50, "right": 16, "top": 36, "bottom": 30},
                        "dataset": {"source": rl_tr[["Time", "baseline_p_cool_kw", "optimized_p_cool_kw"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "kW"},
                        "series": [
                            {"type": "line", "name": "Baseline (kW)", "showSymbol": False, "lineStyle": {"type": "dashed", "width": 2}, "itemStyle": {"color": "#64748B"}, "encode": {"x": "Time", "y": "baseline_p_cool_kw"}},
                            {"type": "line", "name": "A1 RL (kW)", "showSymbol": False, "lineStyle": {"width": 2.4}, "itemStyle": {"color": "#059669"}, "encode": {"x": "Time", "y": "optimized_p_cool_kw"}},
                        ],
                    },
                    height=300,
                    alt="Live RL baseline versus optimized cooling power",
                )

        # Row 2: CRAC Units Visual + Chiller & Rack Thermal Profile
        c_crac, c_rack = st.columns([1.3, 1.0])
        with c_crac.card("CRAC units (CDZ1–CDZ6)", icon=":material/hvac:", caption="Fan speed %, compressor utilization %, and supply/return air"):
            if crac.empty:
                st.info("No CRAC rows for latest tick.")
            else:
                crac_disp = pd.DataFrame({
                    "Unit": crac["unit_id"].str.upper(),
                    "Supply (°C)": crac["vertiv_supply_air_temperature"].round(1),
                    "Return (°C)": crac["vertiv_return_air_temperature"].round(1),
                    "Fan (%)": crac["vertiv_fan_speed"].round(1),
                    "Comp (%)": crac["vertiv_compressor_utilization"].round(1),
                    "Free Cool": crac["vertiv_free_cooling_status"].map(lambda v: f"{int(round(v * 100))}%"),
                })
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": 40, "right": 12, "top": 34, "bottom": 26},
                        "dataset": {"source": crac_disp[["Unit", "Fan (%)", "Comp (%)"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "%", "min": 0, "max": 100},
                        "series": [
                            {"type": "bar", "name": "Fan (%)", "itemStyle": {"color": "#2563EB"}, "encode": {"x": "Unit", "y": "Fan (%)"}},
                            {"type": "bar", "name": "Comp (%)", "itemStyle": {"color": "#0EA5E9"}, "encode": {"x": "Unit", "y": "Comp (%)"}},
                        ],
                    },
                    height=210,
                    alt="CRAC unit fan speed and compressor utilization percentages",
                )
                st.dataframe(
                    crac_disp,
                    hide_index=True,
                    column_config={
                        "Fan (%)": st.column_config.ProgressColumn("Fan (%)", min_value=0, max_value=100, format="%.1f%%"),
                        "Comp (%)": st.column_config.ProgressColumn("Comp (%)", min_value=0, max_value=100, format="%.1f%%"),
                    },
                    alt="Latest CRAC unit telemetry table",
                )

        with c_rack.card("Rack thermal & chiller loop", icon=":material/thermostat:", caption="Per-rack max/mean inlet temp & chilled-water loop"):
            if not chw.empty:
                chw_r = chw.iloc[0]
                t_sup = float(chw_r["schneider_temp_mandata_c"])
                t_ret = float(chw_r["schneider_temp_ritorno_c"])
                flow = float(chw_r["schneider_portata_1"])
                with st.container(horizontal=True):
                    st.metric("CHW Supply", f"{t_sup:.1f} °C", border=True)
                    st.metric("CHW Return", f"{t_ret:.1f} °C", f"ΔT {t_ret - t_sup:.1f} °C", delta_color="off", border=True)
                    st.metric("CHW Flow", f"{flow:,.0f}", border=True)
            else:
                st.info("No chiller plant rows for latest tick.")

            if not srv.empty:
                rack_agg = (
                    srv.groupby("rack_id", as_index=False)["ipmi_ambient"]
                    .agg(["mean", "max"])
                    .reset_index()
                )
                rack_agg["Rack"] = rack_agg["rack_id"].map(lambda r: f"Rack {int(r)}")
                rack_agg["Mean (°C)"] = rack_agg["mean"].round(2)
                rack_agg["Peak (°C)"] = rack_agg["max"].round(2)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": 45, "right": 15, "top": 34, "bottom": 26},
                        "dataset": {"source": rack_agg[["Rack", "Mean (°C)", "Peak (°C)"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "°C", "min": 15, "max": 35},
                        "series": [
                            {"type": "bar", "name": "Mean (°C)", "itemStyle": {"color": "#38BDF8"}, "encode": {"x": "Rack", "y": "Mean (°C)"}},
                            {
                                "type": "bar",
                                "name": "Peak (°C)",
                                "itemStyle": {"color": "#F59E0B"},
                                "encode": {"x": "Rack", "y": "Peak (°C)"},
                                "markLine": {"silent": True, "data": [{"yAxis": 32.0, "name": "ASHRAE A1 (32°C)"}, {"yAxis": 27.0, "name": "Warn (27°C)"}]},
                            },
                        ],
                    },
                    height=240,
                    alt="Server rack mean and peak inlet temperatures against 32 C ASHRAE A1 limit",
                )

        # Row 3: AI Outputs (Clean if/else — NO inline ternary!)
        t_view = st.segmented_control(
            "AI outputs & pipeline state",
            ["Hotspot forecasts (M1)", "Anomaly alerts (M3)", "RL & pipeline state"],
            default="Hotspot forecasts (M1)",
            required=True,
            key="live_ai_tab",
        )
        if t_view == "Hotspot forecasts (M1)":
            if hs.empty:
                st.info("No hotspot forecast rows for latest tick.")
            else:
                hs_disp = pd.DataFrame({
                    "Server": hs["server_id"],
                    "Rack": hs["rack_id"],
                    "Horizon (min)": hs["horizon_min"],
                    "Current (°C)": hs["current_temp_c"].round(2),
                    "Predicted (°C)": hs["pred_temp_c"].round(2),
                    "Severity": hs["severity"],
                    "Hotspot": hs["is_hotspot"],
                })
                st.dataframe(hs_disp, hide_index=True, alt="Latest Model 1 hotspot forecasts")
        elif t_view == "Anomaly alerts (M3)":
            if anom.empty:
                st.success("0 active anomalies detected.", icon=":material/check_circle:")
            else:
                anom_disp = pd.DataFrame({
                    "Timestamp": anom["ts"],
                    "Task": anom["task_name"],
                    "Entity": anom["affected_entity"],
                    "Severity": anom["severity"],
                    "Score": anom["anomaly_score"].round(2),
                    "Explanation": anom["explanation"],
                })
                st.dataframe(anom_disp, hide_index=True, alt="Recent Model 3 anomaly alerts")
        else:
            if not rl.empty:
                rl_disp = pd.DataFrame({
                    "Timestamp": rl["ts"],
                    "Baseline (kW)": rl["baseline_p_cool_kw"].round(2),
                    "Optimized (kW)": rl["optimized_p_cool_kw"].round(2),
                    "Saved (kWh)": rl["saved_cooling_kwh"].round(3),
                    "Saving (%)": rl["saving_pct_step"].round(2),
                    "Shield Intervened": rl["shield_intervened"],
                    "Violations": rl["thermal_violations"],
                    "Policy": rl["policy_version"],
                })
                st.dataframe(rl_disp, hide_index=True, alt="Latest RL decision")
            else:
                st.info("No RL decision rows yet.")
            if not proc.empty:
                st.dataframe(proc, hide_index=True, alt="Pipeline processing state")

    _live_db_fragment()

else:
    st.info(
        "Streaming live ticks from the 1-day Marconi100 replay (`288` ticks). "
        "Switch to **Live Supabase DB** when your PostgreSQL URI and MQTT pipeline are running.",
        icon=":material/play_circle:",
    )
    if "demo_cursor" not in st.session_state:
        st.session_state.demo_cursor = 24

    sub_demo, rdf_demo = _demo_stream_data()

    @st.fragment(run_every=None if refresh_s == "Off" else refresh_s)
    def _demo_replay_fragment() -> None:
        cur = int(st.session_state.demo_cursor)
        if cur >= len(rdf_demo):
            cur = 24
        st.session_state.demo_cursor = cur + 1

        start = max(0, cur - int(window_ticks))
        win_rdf = rdf_demo.iloc[start:cur].copy()
        win_sub = sub_demo.iloc[start:cur].copy()
        latest_r = win_rdf.iloc[-1]
        latest_s = win_sub.iloc[-1]

        sav_pct = (100.0 * latest_r["saved_kwh"] / latest_r["base_kwh"]) if latest_r["base_kwh"] > 0 else 0.0
        badge = _status_badge(float(latest_r["t_max_c"]), 0)

        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**Status:** {badge}")
            st.caption(
                f"Demo Tick `{cur}/{len(rdf_demo)}`  ·  Timestamp: `{latest_r['ts']}`  ·  "
                f"Refreshed: `{pd.Timestamp.now(tz='UTC').strftime('%H:%M:%S UTC')}`"
            )

        with st.container(horizontal=True):
            st.metric("IT load", f"{latest_r['it_kw']:.1f} kW", border=True)
            st.metric("Baseline cooling", f"{latest_r['base_kw']:.1f} kW", border=True)
            st.metric("A1 RL cooling", f"{latest_r['opt_kw']:.1f} kW", border=True)
            st.metric("Peak rack temp", f"{latest_r['t_max_c']:.2f} °C", "Limit 32.0 °C", delta_color="off", border=True)
            st.metric("Step RL saving", f"{sav_pct:.2f}%", f"+{latest_r['saved_kwh']:.2f} kWh", border=True)

        win_rdf["Time"] = pd.to_datetime(win_rdf["ts"], utc=True).dt.strftime("%H:%M")
        with st.card("Live simulated stream (baseline vs A1 Split RL cooling kW)", icon=":material/sensors:"):
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": 50, "right": 16, "top": 36, "bottom": 30},
                    "dataset": {"source": win_rdf[["Time", "base_kw", "opt_kw", "it_kw"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "kW"},
                    "series": [
                        {"type": "line", "name": "Baseline Cooling (kW)", "showSymbol": False, "lineStyle": {"type": "dashed", "width": 2}, "itemStyle": {"color": "#64748B"}, "encode": {"x": "Time", "y": "base_kw"}},
                        {"type": "line", "name": "A1 Split RL (kW)", "showSymbol": False, "lineStyle": {"width": 2.4}, "itemStyle": {"color": "#059669"}, "encode": {"x": "Time", "y": "opt_kw"}},
                        {"type": "line", "name": "IT Load (kW)", "showSymbol": False, "itemStyle": {"color": "#2563EB"}, "encode": {"x": "Time", "y": "it_kw"}},
                    ],
                },
                height=320,
                alt="Live replay of baseline cooling, A1 Split RL cooling, and IT load",
            )

        crac_live = pd.DataFrame([
            {
                "Unit": f"CDZ{u}",
                "Fan (%)": round(float(latest_s[f"vertiv_cdz{u}_Fan_Speed"]), 1),
                "Comp (%)": round(float(latest_s[f"vertiv_cdz{u}_Compressor_Utilization"]), 1),
                "Free Cool": f"{int(round(float(latest_s[f'vertiv_cdz{u}_Free_Cooling_Status']) * 100))}%",
            }
            for u in range(1, 7)
        ])
        with st.card("Latest CRAC unit state (CDZ1–CDZ6)", icon=":material/hvac:"):
            st.dataframe(
                crac_live,
                hide_index=True,
                column_config={
                    "Fan (%)": st.column_config.ProgressColumn("Fan (%)", min_value=0, max_value=100, format="%.1f%%"),
                    "Comp (%)": st.column_config.ProgressColumn("Comp (%)", min_value=0, max_value=100, format="%.1f%%"),
                },
                alt="Latest CRAC unit state in demo stream",
            )

    _demo_replay_fragment()
