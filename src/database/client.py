"""Read-only Supabase PostgreSQL client for Live Database streaming."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import pandas as pd
import psycopg


@contextmanager
def db_conn(db_url: str) -> Iterator[psycopg.Connection]:
    """Open a short-lived read-only PostgreSQL connection."""
    if not db_url:
        raise RuntimeError("DATABASE_URL is not configured.")
    conn = psycopg.connect(db_url, autocommit=True, connect_timeout=10)
    try:
        yield conn
    finally:
        conn.close()


def fetch_live_snapshot(db_url: str, history_ticks: int = 72) -> dict[str, Any]:
    """Fetch the latest tick and recent trend across all 8 SEE DC tables."""
    with db_conn(db_url) as conn:
        fac = pd.read_sql_query(
            "SELECT ts, scenario_id, logics_tot_kw, logics_tot_ict_kw, logics_cooling_power_kw, logics_pue_calc, is_simulated "
            "FROM public.facility_telemetry ORDER BY ts DESC LIMIT 1;",
            conn,
        )
        if fac.empty:
            return {"empty": True}
        latest_ts = fac["ts"].iloc[0]

        trend = pd.read_sql_query(
            "SELECT ts, logics_tot_kw, logics_tot_ict_kw, logics_cooling_power_kw, logics_pue_calc "
            "FROM public.facility_telemetry ORDER BY ts DESC LIMIT %s;",
            conn,
            params=(int(history_ticks),),
        ).sort_values("ts")

        rl_trend = pd.read_sql_query(
            "SELECT ts, baseline_p_cool_kw, optimized_p_cool_kw, saved_cooling_kwh, saving_pct_step, shield_intervened "
            "FROM public.rl_decisions ORDER BY ts DESC LIMIT %s;",
            conn,
            params=(int(history_ticks),),
        ).sort_values("ts")

        srv = pd.read_sql_query(
            "SELECT server_id, rack_id, z_slot, ipmi_ambient, ipmi_ps_input_power_w, ganglia_cpu_util_pct, ganglia_gpu_temp_max_c "
            "FROM public.server_telemetry WHERE ts = %s ORDER BY rack_id, z_slot;",
            conn,
            params=(latest_ts,),
        )
        crac = pd.read_sql_query(
            "SELECT unit_id, vertiv_supply_air_temperature, vertiv_return_air_temperature, "
            "vertiv_fan_speed, vertiv_compressor_utilization, vertiv_free_cooling_status "
            "FROM public.cooling_unit_telemetry WHERE ts = %s ORDER BY unit_id;",
            conn,
            params=(latest_ts,),
        )
        chw = pd.read_sql_query(
            "SELECT schneider_temp_mandata_c, schneider_temp_ritorno_c, schneider_portata_1 "
            "FROM public.chiller_plant_telemetry WHERE ts = %s LIMIT 1;",
            conn,
            params=(latest_ts,),
        )
        hs = pd.read_sql_query(
            "SELECT server_id, rack_id, horizon_min, current_temp_c, pred_temp_c, severity, is_hotspot "
            "FROM public.hotspot_predictions WHERE ts = %s ORDER BY pred_temp_c DESC LIMIT 40;",
            conn,
            params=(latest_ts,),
        )
        anom = pd.read_sql_query(
            "SELECT ts, task_name, affected_entity, severity, anomaly_score, explanation "
            "FROM public.anomaly_predictions WHERE is_anomaly IS TRUE ORDER BY ts DESC LIMIT 25;",
            conn,
        )
        rl = pd.read_sql_query(
            "SELECT ts, scenario_id, baseline_p_cool_kw, optimized_p_cool_kw, baseline_cooling_kwh, "
            "optimized_cooling_kwh, saved_cooling_kwh, saving_pct_step, shield_intervened, shield_reasons, "
            "thermal_violations, crac_decisions, chw_decisions, policy_version "
            "FROM public.rl_decisions ORDER BY ts DESC LIMIT 1;",
            conn,
        )
        proc = pd.read_sql_query(
            "SELECT model_name, status, COUNT(*) AS ticks, MAX(processed_at) AS last_updated "
            "FROM public.processing_state GROUP BY model_name, status ORDER BY model_name, status;",
            conn,
        )
    return {
        "empty": False,
        "latest_ts": latest_ts,
        "fac": fac,
        "trend": trend,
        "rl_trend": rl_trend,
        "srv": srv,
        "crac": crac,
        "chw": chw,
        "hs": hs,
        "anom": anom,
        "rl": rl,
        "proc": proc,
    }
