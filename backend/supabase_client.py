"""Supabase / PostgreSQL client helpers for SEE DC Platform.

Reuses the existing Supabase database referenced by DATABASE_URL.
All writes are idempotent (UPSERT / ON CONFLICT DO NOTHING).
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row

from config.settings import PLATFORM_ROOT, get_database_url

log = logging.getLogger("supabase_client")

MIGRATION_SQL = PLATFORM_ROOT / "database" / "migrations" / "001_extend_for_platform.sql"


def require_database_url() -> str:
    url = get_database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured. Copy .env.example to .env and set DATABASE_URL.")
    return url


@contextmanager
def db_conn(autocommit: bool = False) -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(require_database_url(), autocommit=autocommit, connect_timeout=15)
    try:
        yield conn
    finally:
        conn.close()


def apply_additive_migration(sql_path: Path = MIGRATION_SQL) -> None:
    """Apply additive migration 001 safely (idempotent, zero drops)."""
    sql = sql_path.read_text(encoding="utf-8")
    with db_conn(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
    log.info("Applied additive migration: %s", sql_path.name)


def register_scenario(
    scenario_id: str,
    name: str,
    description: str,
    expected_ticks: int,
    start_ts: str | None = None,
    end_ts: str | None = None,
    is_simulated: bool = True,
    status: str = "ingesting",
) -> None:
    sql = """
    INSERT INTO scenarios (
        scenario_id, name, description, is_simulated, sampling_interval_s,
        start_ts, end_ts, expected_ticks, status, updated_at
    )
    VALUES (%s, %s, %s, %s, 300, %s, %s, %s, %s, now())
    ON CONFLICT (scenario_id) DO UPDATE SET
        name = EXCLUDED.name,
        description = EXCLUDED.description,
        start_ts = COALESCE(EXCLUDED.start_ts, scenarios.start_ts),
        end_ts = COALESCE(EXCLUDED.end_ts, scenarios.end_ts),
        expected_ticks = COALESCE(EXCLUDED.expected_ticks, scenarios.expected_ticks),
        status = EXCLUDED.status,
        updated_at = now();
    """
    with db_conn(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (scenario_id, name, description, is_simulated, start_ts, end_ts, expected_ticks, status))


def fetch_table_counts() -> dict[str, int]:
    tables = [
        "servers_meta", "cooling_units_meta", "chiller_units_meta",
        "facility_telemetry", "site_weather_telemetry", "cooling_unit_telemetry",
        "chiller_plant_telemetry", "server_telemetry",
        "scenarios", "processing_state", "hotspot_predictions",
        "anomaly_predictions", "rl_decisions", "scenario_summaries",
    ]
    out: dict[str, int] = {}
    with db_conn(autocommit=True) as conn:
        with conn.cursor() as cur:
            for t in tables:
                cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name=%s);",
                    (t,),
                )
                if cur.fetchone()[0]:
                    cur.execute(f"SELECT COUNT(*) FROM public.{t};")
                    out[t] = int(cur.fetchone()[0])
                else:
                    out[t] = -1
    return out


def fetch_scenario_list() -> list[dict[str, Any]]:
    with db_conn(autocommit=True) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM scenarios ORDER BY created_at DESC;")
            return [dict(r) for r in cur.fetchall()]


def fetch_scenario_summary(scenario_id: str) -> dict[str, Any] | None:
    with db_conn(autocommit=True) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM scenario_summaries WHERE scenario_id = %s;", (scenario_id,))
            row = cur.fetchone()
            return dict(row) if row else None


def fetch_unprocessed_timestamps(scenario_id: str, model_name: str, limit: int = 5000) -> list[Any]:
    """Return chronological timestamps in facility_telemetry NOT yet marked 'done' for `model_name`."""
    sql = """
    SELECT f.ts
    FROM facility_telemetry f
    LEFT JOIN processing_state ps
      ON ps.scenario_id = %s AND ps.ts = f.ts AND ps.model_name = %s
    WHERE f.scenario_id = %s
      AND (ps.status IS NULL OR ps.status <> 'done')
    ORDER BY f.ts ASC
    LIMIT %s;
    """
    with db_conn(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (scenario_id, model_name, scenario_id, limit))
            return [r[0] for r in cur.fetchall()]


def mark_processing_state_batch(rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    sql = """
    INSERT INTO processing_state (scenario_id, ts, model_name, status, model_version, error_message, processed_at)
    VALUES (%s, %s, %s, %s, %s, %s, now())
    ON CONFLICT (scenario_id, ts, model_name) DO UPDATE SET
        status = EXCLUDED.status,
        model_version = EXCLUDED.model_version,
        error_message = EXCLUDED.error_message,
        processed_at = now();
    """
    with db_conn(autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()


def upsert_hotspot_predictions(rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    sql = """
    INSERT INTO hotspot_predictions (
        scenario_id, ts, rack_id, server_id, horizon_min,
        current_temp_c, pred_temp_c, pred_delta_c, is_hotspot, severity, model_version
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (scenario_id, ts, server_id, horizon_min) DO UPDATE SET
        pred_temp_c = EXCLUDED.pred_temp_c,
        pred_delta_c = EXCLUDED.pred_delta_c,
        is_hotspot = EXCLUDED.is_hotspot,
        severity = EXCLUDED.severity,
        model_version = EXCLUDED.model_version;
    """
    with db_conn(autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()


def upsert_anomaly_predictions(rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    sql = """
    INSERT INTO anomaly_predictions (
        scenario_id, ts, task_name, affected_entity, rack_id, server_id,
        anomaly_score, threshold_warn, threshold_crit, is_anomaly, severity,
        explanation, top_features, model_version
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
    ON CONFLICT (scenario_id, ts, task_name, affected_entity) DO UPDATE SET
        anomaly_score = EXCLUDED.anomaly_score,
        is_anomaly = EXCLUDED.is_anomaly,
        severity = EXCLUDED.severity,
        explanation = EXCLUDED.explanation,
        top_features = EXCLUDED.top_features,
        model_version = EXCLUDED.model_version;
    """
    with db_conn(autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()


def upsert_rl_decisions(rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    sql = """
    INSERT INTO rl_decisions (
        scenario_id, ts, input_state, requested_actions_18, executed_actions_18,
        crac_decisions, chw_decisions, shield_intervened, shield_reasons,
        pred_next_t_rack_avg_c, pred_next_t_rack_max_c, pred_next_t_sup_c, pred_next_t_chw_ret_c,
        pred_rack_temps_json, thermal_violations, total_violations,
        baseline_p_cool_kw, optimized_p_cool_kw,
        baseline_cooling_kwh, optimized_cooling_kwh, saved_cooling_kwh, saving_pct_step,
        sim_p_fan_kw_est, sim_p_comp_kw_est, sim_p_cdz_kw_est, sim_p_chiller_kw_est,
        sim_p_pump_kw_est, sim_p_other_kw_est, it_load_kw, policy_version
    )
    VALUES (
        %s, %s, %s::jsonb, %s::jsonb, %s::jsonb,
        %s::jsonb, %s::jsonb, %s, %s,
        %s, %s, %s, %s,
        %s::jsonb, %s, %s,
        %s, %s,
        %s, %s, %s, %s,
        %s, %s, %s, %s,
        %s, %s, %s, %s
    )
    ON CONFLICT (scenario_id, ts) DO UPDATE SET
        requested_actions_18 = EXCLUDED.requested_actions_18,
        executed_actions_18 = EXCLUDED.executed_actions_18,
        crac_decisions = EXCLUDED.crac_decisions,
        chw_decisions = EXCLUDED.chw_decisions,
        shield_intervened = EXCLUDED.shield_intervened,
        shield_reasons = EXCLUDED.shield_reasons,
        baseline_cooling_kwh = EXCLUDED.baseline_cooling_kwh,
        optimized_cooling_kwh = EXCLUDED.optimized_cooling_kwh,
        saved_cooling_kwh = EXCLUDED.saved_cooling_kwh,
        saving_pct_step = EXCLUDED.saving_pct_step,
        policy_version = EXCLUDED.policy_version;
    """
    with db_conn(autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()


def upsert_scenario_summary(summary: dict[str, Any]) -> None:
    sql = """
    INSERT INTO scenario_summaries (
        scenario_id, start_ts, end_ts, duration_hours,
        total_ticks_received, total_ticks_processed,
        hotspot_count, affected_racks_hotspot,
        anomaly_count_server, anomaly_count_plant, affected_equipment_anom,
        rl_decision_count, crac_action_stats, chw_control_stats,
        shield_interventions, thermal_violations, total_violations,
        baseline_cooling_kwh, optimized_cooling_kwh, total_saved_kwh, total_saving_pct,
        daily_savings_json, model_status, processing_status, updated_at
    )
    VALUES (
        %s, %s, %s, %s,
        %s, %s,
        %s, %s::jsonb,
        %s, %s, %s::jsonb,
        %s, %s::jsonb, %s::jsonb,
        %s, %s, %s,
        %s, %s, %s, %s,
        %s::jsonb, %s::jsonb, %s, now()
    )
    ON CONFLICT (scenario_id) DO UPDATE SET
        start_ts = EXCLUDED.start_ts,
        end_ts = EXCLUDED.end_ts,
        duration_hours = EXCLUDED.duration_hours,
        total_ticks_received = EXCLUDED.total_ticks_received,
        total_ticks_processed = EXCLUDED.total_ticks_processed,
        hotspot_count = EXCLUDED.hotspot_count,
        affected_racks_hotspot = EXCLUDED.affected_racks_hotspot,
        anomaly_count_server = EXCLUDED.anomaly_count_server,
        anomaly_count_plant = EXCLUDED.anomaly_count_plant,
        affected_equipment_anom = EXCLUDED.affected_equipment_anom,
        rl_decision_count = EXCLUDED.rl_decision_count,
        crac_action_stats = EXCLUDED.crac_action_stats,
        chw_control_stats = EXCLUDED.chw_control_stats,
        shield_interventions = EXCLUDED.shield_interventions,
        thermal_violations = EXCLUDED.thermal_violations,
        total_violations = EXCLUDED.total_violations,
        baseline_cooling_kwh = EXCLUDED.baseline_cooling_kwh,
        optimized_cooling_kwh = EXCLUDED.optimized_cooling_kwh,
        total_saved_kwh = EXCLUDED.total_saved_kwh,
        total_saving_pct = EXCLUDED.total_saving_pct,
        daily_savings_json = EXCLUDED.daily_savings_json,
        model_status = EXCLUDED.model_status,
        processing_status = EXCLUDED.processing_status,
        updated_at = now();
    """
    with db_conn(autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    summary["scenario_id"],
                    summary["start_ts"],
                    summary["end_ts"],
                    summary["duration_hours"],
                    summary["total_ticks_received"],
                    summary["total_ticks_processed"],
                    summary["hotspot_count"],
                    json.dumps(summary["affected_racks_hotspot"]),
                    summary["anomaly_count_server"],
                    summary["anomaly_count_plant"],
                    json.dumps(summary["affected_equipment_anom"]),
                    summary["rl_decision_count"],
                    json.dumps(summary["crac_action_stats"]),
                    json.dumps(summary["chw_control_stats"]),
                    summary["shield_interventions"],
                    summary["thermal_violations"],
                    summary["total_violations"],
                    summary["baseline_cooling_kwh"],
                    summary["optimized_cooling_kwh"],
                    summary["total_saved_kwh"],
                    summary["total_saving_pct"],
                    json.dumps(summary["daily_savings_json"]),
                    json.dumps(summary["model_status"]),
                    summary["processing_status"],
                ),
            )
