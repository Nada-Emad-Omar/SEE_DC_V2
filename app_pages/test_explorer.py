"""Offline Test Set Explorer — Overall, Monthly, and Daily evaluation of A1 Split RL & Model 3."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from src.config.settings import MODEL1_METRICS_PATH, MODEL3_MANIFEST_PATH
from src.data.test_loader import load_test_dataset
from src.rl.a1_controller import evaluate_a1_on_frame
from src.rl.anomaly_eval import evaluate_model3_plant_anomalies


@st.cache_data
def _cached_test_df() -> pd.DataFrame:
    return load_test_dataset()


@st.cache_data(show_spinner="Running frozen A1 Split RL (16+2) + Safety Shield...")
def _cached_a1_eval(sub: pd.DataFrame, key: str) -> dict:
    return evaluate_a1_on_frame(sub)


@st.cache_data(show_spinner="Running Model 3 (CatBoost Residual) anomaly detector...")
def _cached_m3_eval(sub: pd.DataFrame, key: str) -> pd.DataFrame:
    return evaluate_model3_plant_anomalies(sub)


def _gap_break_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Insert NaN break rows across >1h timestamp gaps so ECharts lines do not bridge gaps."""
    out = df[["ts", *cols]].copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    diffs = out["ts"].diff().dt.total_seconds()
    gaps = diffs[diffs > 3600.0].index.tolist()
    if gaps:
        breaks = []
        for idx in gaps:
            row = {"ts": out["ts"].iloc[idx - 1] + pd.Timedelta(seconds=1)}
            for c in cols:
                row[c] = np.nan
            breaks.append(row)
        out = pd.concat([out, pd.DataFrame(breaks)], ignore_index=True).sort_values("ts")
    out["ts_str"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M")
    return out


st.title("Offline test set explorer", anchor=False)
st.caption(
    "Evaluate the frozen **A1 Split RL (16+2)** policy, **Safety Shield**, and **Model 3 Anomaly Detector** "
    "across the official 3,375-row unseen Marconi100 test split (281.17 hours)."
)

df_all = _cached_test_df()
months = sorted(df_all["ym"].unique().tolist())
month_labels = {ym: df_all.loc[df_all["ym"] == ym, "month_label"].iloc[0] for ym in months}

# Filter toolbar
with st.container(border=True):
    f1, f2, f3 = st.columns([1.4, 1.3, 1.3], vertical_alignment="bottom")
    with f1:
        scope = st.segmented_control(
            "Evaluation scope",
            ["Overall test set", "By month", "By day"],
            default="Overall test set",
            required=True,
            key="test_scope",
        )
    if scope == "Overall test set":
        sub = df_all
        eval_key = "full_3375"
        scope_desc = "Full unseen test set (all 4 months, 16 days)"
    elif scope == "By month":
        with f2:
            ym = st.selectbox(
                "Month",
                months,
                format_func=lambda m: f"{month_labels[m]} — {len(df_all[df_all['ym'] == m]):,} ticks",
                key="test_month_only",
            )
        sub = df_all[df_all["ym"] == ym].reset_index(drop=True)
        eval_key = f"ym_{ym}"
        n_days = sub["day"].nunique()
        scope_desc = f"Month {month_labels[ym]} ({n_days} available days)"
    else:
        with f2:
            ym = st.selectbox(
                "Month",
                months,
                format_func=lambda m: month_labels[m],
                key="test_month_day",
            )
        days = sorted(df_all[df_all["ym"] == ym]["day"].unique().tolist())
        with f3:
            day = st.selectbox(
                "Available day",
                days,
                format_func=lambda d: f"{d} ({len(df_all[df_all['day'] == d]):,} ticks)",
                key="test_day",
            )
        sub = df_all[df_all["day"] == day].reset_index(drop=True)
        eval_key = f"day_{day}"
        scope_desc = f"Single day {day}"

st.caption(
    f"**Active slice:** {scope_desc} · **Range:** `{sub['ts_dt'].min().strftime('%Y-%m-%d %H:%M UTC')}` → "
    f"`{sub['ts_dt'].max().strftime('%Y-%m-%d %H:%M UTC')}` · **Rows:** `{len(sub):,}`"
)

res = _cached_a1_eval(sub, eval_key)
rdf = res["df"]

# Sparklines (downsampled to <= 48 points)
step = max(1, len(rdf) // 48)
spark_opt = rdf["opt_kw"].iloc[::step].round(2).tolist()
spark_sav = rdf["saved_kwh"].iloc[::step].round(3).tolist()
spark_tmp = rdf["t_max_c"].iloc[::step].round(2).tolist()

# KPI Row
with st.container(horizontal=True):
    st.metric(
        "Baseline cooling (sim)",
        f"{res['base_kwh']:,.1f} kWh",
        border=True,
        help="Simulated cooling energy under historical Marconi100 control.",
    )
    st.metric(
        "A1 Split RL cooling (sim)",
        f"{res['opt_kwh']:,.1f} kWh",
        border=True,
        chart_data=spark_opt,
        chart_type="line",
        help="Simulated cooling energy under frozen A1 Split RL (16+2) + Safety Shield.",
    )
    st.metric(
        "Cooling energy saved",
        f"{res['saved_kwh']:,.1f} kWh",
        f"+{res['saving_pct']:.2f}%",
        border=True,
        chart_data=spark_sav,
        chart_type="bar",
        help="Official 281.17 h full-test reference saving is +11.55% (9,726.8 kWh).",
    )
    st.metric(
        "Peak rack temperature",
        f"{res['peak_tmax_c']:.2f} °C",
        f"Limit 32.0 °C",
        delta_color="off",
        border=True,
        chart_data=spark_tmp,
        chart_type="line",
        help="Maximum simulated rack temperature vs ASHRAE A1 32.0 °C hard ceiling.",
    )
    st.metric(
        "Safety & violations",
        f"{res['thermal_violations']} viol.",
        f"{res['shield_interventions']:,} shield guards",
        delta_color="off",
        border=True,
        help="Thermal constraint violations and 3-step Safety Shield interventions.",
    )

# Dashboard sections
view_tab = st.segmented_control(
    "Dashboard section",
    ["Power & savings", "Thermal & safety", "CRAC & chiller", "AI anomalies & models", "Data & export"],
    default="Power & savings",
    required=True,
    key="test_view_tab",
)

if view_tab == "Power & savings":
    pwr_src = _gap_break_frame(rdf, ["base_kw", "opt_kw", "it_kw"]).rename(
        columns={"ts_str": "Time", "base_kw": "Baseline Cooling (kW)", "opt_kw": "A1 Split RL Cooling (kW)", "it_kw": "IT Load (kW)"}
    )
    with st.card(
        "Cooling power comparison (baseline vs A1 Split RL)",
        icon=":material/bolt:",
        caption="Gap-aware 5-minute simulated cooling power (kW) with interactive zoom slider",
    ):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": 50, "right": 20, "top": 36, "bottom": 65},
                "dataset": {"source": pwr_src[["Time", "Baseline Cooling (kW)", "A1 Split RL Cooling (kW)"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "kW"},
                "dataZoom": [{"type": "inside"}, {"type": "slider", "bottom": 10}],
                "series": [
                    {
                        "type": "line",
                        "name": "Baseline Cooling (kW)",
                        "showSymbol": False,
                        "lineStyle": {"type": "dashed", "width": 2},
                        "encode": {"x": "Time", "y": "Baseline Cooling (kW)"},
                    },
                    {
                        "type": "line",
                        "name": "A1 Split RL Cooling (kW)",
                        "showSymbol": False,
                        "lineStyle": {"width": 2.2},
                        "encode": {"x": "Time", "y": "A1 Split RL Cooling (kW)"},
                    },
                ],
            },
            height=380,
            alt="Cooling power comparison showing A1 Split RL consistently below historical baseline",
        )

    c_left, c_right = st.columns(2)
    daily_agg = (
        rdf.assign(day=pd.to_datetime(rdf["ts"], utc=True).dt.strftime("%Y-%m-%d"))
        .groupby("day", as_index=False)[["base_kwh", "opt_kwh", "saved_kwh"]]
        .sum()
    )
    daily_agg["saving_pct"] = (100.0 * daily_agg["saved_kwh"] / daily_agg["base_kwh"]).round(2)

    with c_left.card("Energy saved by day (kWh)", icon=":material/battery_charging_full:"):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 50, "right": 15, "top": 20, "bottom": 40},
                "dataset": {"source": daily_agg[["day", "saved_kwh"]]},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 30}},
                "yAxis": {"type": "value", "name": "kWh"},
                "series": [{"type": "bar", "name": "Saved (kWh)", "encode": {"x": "day", "y": "saved_kwh"}}],
            },
            height=300,
            alt="Daily cooling energy saved in kWh across available test days",
        )

    with c_right.card("IT load vs cooling power", icon=":material/memory:"):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": 50, "right": 15, "top": 36, "bottom": 40},
                "dataset": {"source": pwr_src[["Time", "IT Load (kW)", "A1 Split RL Cooling (kW)"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "kW"},
                "series": [
                    {"type": "line", "name": "IT Load (kW)", "showSymbol": False, "encode": {"x": "Time", "y": "IT Load (kW)"}},
                    {"type": "line", "name": "A1 Split RL Cooling (kW)", "showSymbol": False, "encode": {"x": "Time", "y": "A1 Split RL Cooling (kW)"}},
                ],
            },
            height=300,
            alt="IT load compared to optimized cooling power over time",
        )

elif view_tab == "Thermal & safety":
    tmp_src = _gap_break_frame(rdf, ["t_max_c", "base_tmax_c", "t_avg_c", "t_sup_c"]).rename(
        columns={
            "ts_str": "Time",
            "t_max_c": "RL Peak Rack (°C)",
            "base_tmax_c": "Baseline Peak Rack (°C)",
            "t_avg_c": "RL Mean Rack (°C)",
            "t_sup_c": "Supply Air (°C)",
        }
    )
    with st.card(
        "Rack & supply air thermal envelope (ASHRAE A1 32.0 °C limit)",
        icon=":material/thermostat:",
        caption="Peak rack temperature stays safely below the 32.0 °C ASHRAE A1 ceiling",
    ):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": 50, "right": 20, "top": 36, "bottom": 65},
                "dataset": {"source": tmp_src[["Time", "RL Peak Rack (°C)", "Baseline Peak Rack (°C)", "RL Mean Rack (°C)", "Supply Air (°C)"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "°C", "min": 14, "max": 35},
                "dataZoom": [{"type": "inside"}, {"type": "slider", "bottom": 10}],
                "series": [
                    {
                        "type": "line",
                        "name": "RL Peak Rack (°C)",
                        "showSymbol": False,
                        "encode": {"x": "Time", "y": "RL Peak Rack (°C)"},
                        "markLine": {
                            "silent": True,
                            "data": [
                                {"yAxis": 32.0, "name": "ASHRAE A1 Hard Limit (32°C)"},
                                {"yAxis": 27.0, "name": "Hotspot Warn (27°C)"},
                            ],
                        },
                    },
                    {"type": "line", "name": "Baseline Peak Rack (°C)", "showSymbol": False, "lineStyle": {"type": "dashed"}, "encode": {"x": "Time", "y": "Baseline Peak Rack (°C)"}},
                    {"type": "line", "name": "RL Mean Rack (°C)", "showSymbol": False, "encode": {"x": "Time", "y": "RL Mean Rack (°C)"}},
                    {"type": "line", "name": "Supply Air (°C)", "showSymbol": False, "encode": {"x": "Time", "y": "Supply Air (°C)"}},
                ],
            },
            height=380,
            alt="Rack peak, mean, and supply air temperatures against the 32 C ASHRAE A1 threshold",
        )

    c_sh1, c_sh2 = st.columns(2)
    shield_rows = rdf[rdf["shield_intervened"]]
    with c_sh1.card("Safety Shield intervention summary", icon=":material/shield:"):
        st.metric("Total shield interventions", f"{len(shield_rows):,} / {len(rdf):,} ticks")
        if not shield_rows.empty:
            reasons = (
                shield_rows["shield_reasons"]
                .str.split("|")
                .explode()
                .value_counts()
                .reset_index()
            )
            reasons.columns = ["Constraint / Reason", "Count"]
            st.dataframe(reasons, hide_index=True, alt="Safety Shield intervention counts by constraint")
        else:
            st.success("Zero Safety Shield interventions needed in this slice.", icon=":material/check_circle:")

    with c_sh2.card("Outdoor weather vs rack peak temperature", icon=":material/wb_sunny:"):
        wx_src = _gap_break_frame(rdf, ["weather_temp_c", "t_max_c"]).rename(
            columns={"ts_str": "Time", "weather_temp_c": "Outdoor (°C)", "t_max_c": "RL Peak Rack (°C)"}
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": 45, "right": 15, "top": 36, "bottom": 35},
                "dataset": {"source": wx_src},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "°C"},
                "series": [
                    {"type": "line", "name": "Outdoor (°C)", "showSymbol": False, "encode": {"x": "Time", "y": "Outdoor (°C)"}},
                    {"type": "line", "name": "RL Peak Rack (°C)", "showSymbol": False, "encode": {"x": "Time", "y": "RL Peak Rack (°C)"}},
                ],
            },
            height=280,
            alt="Outdoor ambient temperature compared to peak rack temperature",
        )

elif view_tab == "CRAC & chiller":
    ctrl_src = _gap_break_frame(
        rdf, ["fan_pct", "base_fan_pct", "comp_pct", "base_comp_pct", "chw_sup_c", "base_chw_sup_c"]
    ).rename(
        columns={
            "ts_str": "Time",
            "fan_pct": "RL Fan (%)",
            "base_fan_pct": "Hist Fan (%)",
            "comp_pct": "RL Comp (%)",
            "base_comp_pct": "Hist Comp (%)",
            "chw_sup_c": "RL CHW Supply (°C)",
            "base_chw_sup_c": "Hist CHW Supply (°C)",
        }
    )
    c1, c2 = st.columns(2)
    with c1.card("CRAC fan & compressor utilization (RL vs historical)", icon=":material/mode_fan:"):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": 45, "right": 15, "top": 36, "bottom": 55},
                "dataset": {"source": ctrl_src[["Time", "RL Fan (%)", "Hist Fan (%)", "RL Comp (%)", "Hist Comp (%)"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "%", "min": 0, "max": 100},
                "dataZoom": [{"type": "inside"}, {"type": "slider", "bottom": 8}],
                "series": [
                    {"type": "line", "name": "RL Fan (%)", "showSymbol": False, "encode": {"x": "Time", "y": "RL Fan (%)"}},
                    {"type": "line", "name": "Hist Fan (%)", "showSymbol": False, "lineStyle": {"type": "dashed"}, "encode": {"x": "Time", "y": "Hist Fan (%)"}},
                    {"type": "line", "name": "RL Comp (%)", "showSymbol": False, "encode": {"x": "Time", "y": "RL Comp (%)"}},
                    {"type": "line", "name": "Hist Comp (%)", "showSymbol": False, "lineStyle": {"type": "dashed"}, "encode": {"x": "Time", "y": "Hist Comp (%)"}},
                ],
            },
            height=330,
            alt="CRAC fan speed and compressor utilization comparing RL policy to historical control",
        )

    with c2.card("Chilled water supply setpoint (RL vs historical)", icon=":material/water_drop:"):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": 45, "right": 15, "top": 36, "bottom": 55},
                "dataset": {"source": ctrl_src[["Time", "RL CHW Supply (°C)", "Hist CHW Supply (°C)"]]},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "°C", "min": 14, "max": 23},
                "dataZoom": [{"type": "inside"}, {"type": "slider", "bottom": 8}],
                "series": [
                    {"type": "line", "name": "RL CHW Supply (°C)", "showSymbol": False, "encode": {"x": "Time", "y": "RL CHW Supply (°C)"}},
                    {"type": "line", "name": "Hist CHW Supply (°C)", "showSymbol": False, "lineStyle": {"type": "dashed"}, "encode": {"x": "Time", "y": "Hist CHW Supply (°C)"}},
                ],
            },
            height=330,
            alt="Chilled water supply temperature comparing RL optimization to historical setpoint",
        )

    # Historical per-CRAC summary (cdz1..cdz6)
    crac_rows = []
    for u in range(1, 7):
        f_col = f"vertiv_cdz{u}_Fan_Speed"
        c_col = f"vertiv_cdz{u}_Compressor_Utilization"
        fc_col = f"vertiv_cdz{u}_Free_Cooling_Status"
        if f_col in sub.columns:
            crac_rows.append({
                "Unit": f"CDZ{u}",
                "Mean Fan (%)": round(float(sub[f_col].mean()), 1),
                "Mean Compressor (%)": round(float(sub[c_col].mean()), 1) if c_col in sub.columns else 0.0,
                "Free Cooling Active (%)": round(100.0 * float(sub[fc_col].mean()), 1) if fc_col in sub.columns else 0.0,
                "FC Hardware": "Yes" if u <= 4 else "No (CDZ5-6)",
            })
    if crac_rows:
        with st.card("Historical CRAC unit telemetry breakdown (CDZ1–CDZ6)", icon=":material/hvac:"):
            st.dataframe(pd.DataFrame(crac_rows), hide_index=True, alt="Historical CRAC unit fan, compressor, and free cooling averages")

elif view_tab == "AI anomalies & models":
    m3_df = _cached_m3_eval(sub, eval_key)
    if m3_df.empty:
        st.info("Model 3 Task 2 requires at least 6 chronological ticks in the selected slice.")
    else:
        n_anom = int(m3_df["is_anomaly"].sum())
        n_crit = int((m3_df["severity"] == "CRIT").sum())
        with st.container(horizontal=True):
            st.metric("Model 3 plant ticks scored", f"{len(m3_df):,}", border=True)
            st.metric("Plant anomalies flagged", f"{n_anom}", border=True)
            st.metric("Critical severity", f"{n_crit}", border=True)
            st.metric("Max anomaly score (%)", f"{m3_df['anomaly_score'].max():.2f}%", border=True)

        m3_plot = m3_df.copy()
        m3_plot["Time"] = pd.to_datetime(m3_plot["ts"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
        warn_th = float(m3_plot["threshold_warn"].iloc[0])
        crit_th = float(m3_plot["threshold_crit"].iloc[0])

        with st.card(
            "Model 3 Task 2 — Cooling plant residual anomaly score",
            icon=":material/warning:",
            caption="CatBoost_Residual percentage deviation between expected and actual cooling power",
        ):
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 50, "right": 20, "top": 25, "bottom": 60},
                    "dataset": {"source": m3_plot[["Time", "anomaly_score"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "Score (%)"},
                    "dataZoom": [{"type": "inside"}, {"type": "slider", "bottom": 10}],
                    "series": [
                        {
                            "type": "line",
                            "name": "Anomaly Score (%)",
                            "showSymbol": False,
                            "encode": {"x": "Time", "y": "anomaly_score"},
                            "markLine": {
                                "silent": True,
                                "data": [
                                    {"yAxis": warn_th, "name": f"WARN ({warn_th:.2f}%)"},
                                    {"yAxis": crit_th, "name": f"CRIT ({crit_th:.2f}%)"},
                                ],
                            },
                        }
                    ],
                },
                height=320,
                alt="Cooling plant residual anomaly score over time with WARN and CRIT thresholds",
            )

        flagged = m3_df[m3_df["is_anomaly"]].copy()
        with st.card("Flagged plant anomaly events", icon=":material/list_alt:"):
            if flagged.empty:
                st.success("No cooling-plant residual anomalies exceeded thresholds in this slice.", icon=":material/check_circle:")
            else:
                st.dataframe(flagged, hide_index=True, alt="Flagged cooling plant anomaly events and explanations")

    # Bundled Model 1 & Model 3 Benchmark Reference
    with st.expander("Model 1 (Hotspot) & Model 3 (Anomaly) offline benchmark summary", on_change="rerun") as exp:
        if exp.open:
            b1, b2 = st.columns(2)
            with b1:
                st.markdown("**Model 1 — LightGBM Hotspot Forecaster (`model1_lgbm_mono_perunit_v1`)**")
                if MODEL1_METRICS_PATH.exists():
                    m1 = json.loads(MODEL1_METRICS_PATH.read_text(encoding="utf-8"))
                    st.dataframe(pd.DataFrame(m1["metrics"]), hide_index=True, alt="Model 1 validation and test metrics")
            with b2:
                st.markdown("**Model 3 — Dual-Task Anomaly Detector (`model3_final_dual_task`)**")
                if MODEL3_MANIFEST_PATH.exists():
                    m3m = json.loads(MODEL3_MANIFEST_PATH.read_text(encoding="utf-8"))
                    st.json({"task1": m3m["task1"]["thresholds"], "task2": m3m["task2"]["thresholds"]})

else:
    with st.card("Evaluated RL & telemetry table", icon=":material/table_view:"):
        st.download_button(
            "Download evaluated slice (CSV)",
            data=rdf.to_csv(index=False).encode("utf-8"),
            file_name=f"see_dc_eval_{eval_key}.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(rdf.tail(250), hide_index=True, alt="Evaluated A1 Split RL per-tick results")
