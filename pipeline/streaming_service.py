"""True Tick-by-Tick Streaming Digital-Twin Engine for SEE DC Platform.

Architecture:
  Publisher -> MQTT Broker (QoS 1) -> Subscriber -> Bounded Queue (backpressure)
    -> [Live DB commit OR explicit offline mode]
    -> Rolling History Buffer (resets cleanly on seasonal gaps > 60 min)
    -> Model 1 Hotspot (61 feats, +15m/+60m forecasts)
    -> Model 3 Task 1 Server Anomaly (15 feats, immediate)
    -> Model 3 Task 2 Plant Residual Anomaly (21 feats, strictly requires 6 real contiguous ticks!)
    -> Active A1 Split RL 16+2 + ASHRAE A1 Safety Shield (22 obs -> 16 CRAC + 2 CHW actions)
    -> Incremental AI DB Writes (idempotent UPSERT + processing_state)

Tracks separate live counters:
  published, received, stored (confirmed DB commit!), ai_processed, rl_decisions, failed
And exact per-stage wall-clock timing breakdown (ms/tick & total s).
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from backend import supabase_client as db
from backend.mqtt_subscriber import TickIngestor, build_mqtt_client, parse_tick
from config.settings import CRAC_IDS, RACK_IDS, STEP_HOURS, get_mqtt_profile
from models.anomaly_detection.detector import AnomalyDetector
from models.hotspot_detection.predictor import HotspotDetector
from models.split_rl_optimization.controller import SplitCRACChillerRL
from models.split_rl_optimization.energy_accounting import EnergyAccumulator
from mqtt.publisher import build_client as build_pub_client

log = logging.getLogger("streaming_service")


@dataclass
class StageTimings:
    mqtt_publish_s: float = 0.0
    mqtt_transit_s: float = 0.0
    telemetry_db_s: float = 0.0
    feature_prep_s: float = 0.0
    model1_infer_s: float = 0.0
    model3_t1_infer_s: float = 0.0
    model3_t2_infer_s: float = 0.0
    rl_shield_infer_s: float = 0.0
    ai_db_write_s: float = 0.0
    total_wall_s: float = 0.0

    def as_dict(self, n_ticks: int) -> dict[str, Any]:
        denom = max(n_ticks, 1)
        fields = [
            "mqtt_publish_s", "mqtt_transit_s", "telemetry_db_s", "feature_prep_s",
            "model1_infer_s", "model3_t1_infer_s", "model3_t2_infer_s",
            "rl_shield_infer_s", "ai_db_write_s",
        ]
        return {
            "total_wall_s": round(self.total_wall_s, 3),
            "per_stage_total_s": {k: round(getattr(self, k), 3) for k in fields},
            "per_stage_avg_ms": {k.replace("_s", "_ms"): round(1000.0 * getattr(self, k) / denom, 2) for k in fields},
        }


@dataclass
class StreamingCounters:
    total_expected: int = 0
    published: int = 0
    received: int = 0
    stored: int = 0
    ai_processed: int = 0
    rl_decisions: int = 0
    failed: int = 0
    hotspot_warnings: int = 0
    srv_anomalies: int = 0
    plant_anomalies: int = 0
    shield_interventions: int = 0
    thermal_violations: int = 0
    sim_time: str = "—"
    model1_status: str = "Waiting"
    model3_t1_status: str = "Waiting"
    model3_t2_status: str = "Warming up (0/6)"
    split_rl_status: str = "Waiting"
    current_status: str = "Initializing"
    queue_depth: int = 0
    errors: list[str] = field(default_factory=list)


class TickByTickAIProcessor:
    """Stateful single-tick incremental processor with real rolling buffers & gap resets."""

    def __init__(
        self,
        scenario_id: str,
        hotspot_detector: HotspotDetector,
        anomaly_detector: AnomalyDetector,
        split_rl: SplitCRACChillerRL,
        write_to_db: bool = False,
        max_history: int = 12,
    ) -> None:
        self.scenario_id = scenario_id
        self.hs = hotspot_detector
        self.ad = anomaly_detector
        self.rl = split_rl
        self.write_to_db = write_to_db
        self.max_history = max(max_history, self.ad.task2_min_history)
        self.t2_min_hist = self.ad.task2_min_history

        self.cool_buf: deque[dict[str, Any]] = deque(maxlen=self.max_history)
        self.srv_buf_by_id: dict[int, deque[tuple[float, float]]] = {}  # server_id -> deque[(power_w, ambient_c)]
        self.last_ts: pd.Timestamp | None = None
        self.nominal_dt_h: float | None = None
        self.segment_ticks = 0
        self.total_ticks = 0
        self.total_dt_hours = 0.0
        self.step_minutes_seen: list[float] = []

        self.acc = EnergyAccumulator(dt_hours=STEP_HOURS)
        self.crac_exec_log = {u: {"fan": [], "comp": [], "fc": []} for u in CRAC_IDS}
        self.chw_exec_log = {"chw_sup_c": [], "chw_flow": []}
        self.hs_racks: set[int] = set()
        self.affected_eq: set[str] = set()
        self.hs_rows_total = 0
        self.srv_anom_rows_total = 0
        self.plant_anom_rows_total = 0
        self.hs_active_total = 0
        self.srv_anom_active_total = 0
        self.plant_anom_active_total = 0
        self.rl_rows_total = 0
        self.shield_cnt = 0
        self.therm_viol_cnt = 0
        self.total_viol_cnt = 0
        self.start_ts: str | None = None
        self.end_ts: str | None = None
        self.timings = StageTimings()
        self.is_simulated = False

    def _reset_buffers_for_new_segment(self) -> None:
        self.cool_buf.clear()
        self.srv_buf_by_id.clear()
        self.segment_ticks = 0

    @staticmethod
    def _extract_cooling_row(tick: dict[str, Any], ts_dt: pd.Timestamp) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
        fac = tick["facility"]
        w = tick["site_weather"]
        units = tick["cooling_units"]
        ch = tick["chiller_plant"][0]

        def _mean(key: str, default: float = 0.0) -> float:
            vals = [float(u[key]) for u in units if u.get(key) is not None]
            return float(np.mean(vals)) if vals else default

        per_unit: dict[str, dict[str, float]] = {}
        for u in units:
            uid = u["unit_id"]
            per_unit[uid] = {
                "sup": float(u["vertiv_Supply_Air_Temperature"]) if u.get("vertiv_Supply_Air_Temperature") is not None else 0.0,
                "fan": float(u["vertiv_Fan_Speed"]) if u.get("vertiv_Fan_Speed") is not None else 0.0,
                "comp": float(u["vertiv_Compressor_Utilization"]) if u.get("vertiv_Compressor_Utilization") is not None else 0.0,
                "fc": 0.0 if uid in ("cdz5", "cdz6") else float(u.get("vertiv_Free_Cooling_Status") or 0.0),
            }

        mins = ts_dt.hour * 60 + ts_dt.minute
        tod_sin = float(np.sin(2.0 * np.pi * mins / 1440.0))
        tod_cos = float(np.cos(2.0 * np.pi * mins / 1440.0))
        row = {
            "ts": ts_dt,
            "logics_Tot_ict_kw": float(fac["logics_Tot_ict_kw"]),
            "logics_cooling_power_kw": float(fac["logics_cooling_power_kw"]),
            "logics_Pue_calc": float(fac["logics_Pue_calc"]),
            "weather_temp_c": float(w["weather_temp_c"]),
            "weather_humidity_pct": float(w["weather_humidity_pct"]),
            "weather_wind_speed_ms": float(w.get("weather_wind_speed_ms") or 0.0),
            "vertiv_avg_Supply_Air_Temperature": _mean("vertiv_Supply_Air_Temperature"),
            "vertiv_avg_Return_Air_Temperature": _mean("vertiv_Return_Air_Temperature"),
            "vertiv_avg_Fan_Speed": _mean("vertiv_Fan_Speed"),
            "vertiv_avg_Compressor_Utilization": _mean("vertiv_Compressor_Utilization"),
            "vertiv_avg_Free_Cooling_Status": _mean("vertiv_Free_Cooling_Status"),
            "schneider_Temp_mandata_c": float(ch["schneider_Temp_mandata_c"]),
            "schneider_Temp_ritorno_c": float(ch["schneider_Temp_ritorno_c"]),
            "schneider_Portata_1": float(ch["schneider_Portata_1"]),
            "tod_sin": tod_sin,
            "tod_cos": tod_cos,
            "derived_tod_sin": tod_sin,
            "derived_tod_cos": tod_cos,
        }
        return row, per_unit

    def process_tick(self, tick: dict[str, Any]) -> dict[str, Any]:
        """Process ONE tick immediately using real chronological rolling buffers."""
        t_prep0 = time.perf_counter()
        ts_dt = pd.to_datetime(tick["ts"], utc=True)
        ts_str = ts_dt.isoformat()
        self.is_simulated = self.is_simulated or bool(tick.get("is_simulated", False))
        if self.start_ts is None:
            self.start_ts = ts_str
        self.end_ts = ts_str

        # Detect seasonal gap > 60 min -> clean buffer & simulator state reset
        is_reset = False
        if self.last_ts is None:
            is_reset = True
            step_h = STEP_HOURS
        else:
            diff_h = (ts_dt - self.last_ts).total_seconds() / 3600.0
            if diff_h <= 0 or diff_h > 1.0:
                is_reset = True
                step_h = self.nominal_dt_h or STEP_HOURS
            else:
                step_h = float(diff_h)
                self.nominal_dt_h = step_h if self.nominal_dt_h is None else self.nominal_dt_h
                self.step_minutes_seen.append(step_h * 60.0)
        if is_reset:
            self._reset_buffers_for_new_segment()

        self.last_ts = ts_dt
        self.segment_ticks += 1
        self.total_ticks += 1
        self.total_dt_hours += step_h

        cool_row, per_unit = self._extract_cooling_row(tick, ts_dt)
        self.cool_buf.append(cool_row)

        # Build rolling cooling frame from REAL buffered ticks only
        cool_hist = pd.DataFrame(list(self.cool_buf))
        cool_hist["outdoor_minus_chw_c"] = cool_hist["weather_temp_c"] - cool_hist["schneider_Temp_mandata_c"]
        cool_hist["it_kw_per_flow"] = cool_hist["logics_Tot_ict_kw"] / np.maximum(cool_hist["schneider_Portata_1"].fillna(4797.0), 1.0)
        cool_hist["fan_x_comp"] = cool_hist["vertiv_avg_Fan_Speed"] * cool_hist["vertiv_avg_Compressor_Utilization"] / 100.0
        for col in ("weather_temp_c", "logics_Tot_ict_kw", "vertiv_avg_Compressor_Utilization", "schneider_Portata_1"):
            cool_hist[f"{col}_diff5m"] = cool_hist[col].diff().fillna(0.0)
            cool_hist[f"{col}_rmean30m"] = cool_hist[col].rolling(6, min_periods=1).mean()

        # Build enriched single-tick server frame using REAL rolling server history
        srv_records = []
        sup_vals = [per_unit[u]["sup"] for u in CRAC_IDS if u in per_unit]
        crac_spread = (max(sup_vals) - min(sup_vals)) if sup_vals else 0.0
        rk_acc: dict[int, dict[str, list[float]]] = {rid: {"p": [], "t": [], "g": []} for rid in RACK_IDS}

        for s in tick["servers"]:
            sid = int(s["server_id"])
            rid = int(s["rack_id"])
            amb = float(s["ipmi_ambient"]) if s.get("ipmi_ambient") is not None else np.nan
            pw = float(s["ipmi_ps_input_power_w"]) if s.get("ipmi_ps_input_power_w") is not None else np.nan
            rpm_avg = float(s["ipmi_fan_rpm_avg"]) if s.get("ipmi_fan_rpm_avg") is not None else np.nan
            gpu_p = float(s["ganglia_gpu_power_sum_w"]) if s.get("ganglia_gpu_power_sum_w") is not None else np.nan
            gpu_t = float(s["ganglia_gpu_temp_max_c"]) if s.get("ganglia_gpu_temp_max_c") is not None else np.nan

            buf = self.srv_buf_by_id.setdefault(sid, deque(maxlen=12))
            buf.append((pw, amb))
            p_vals = [x[0] for x in buf if not np.isnan(x[0])]
            t_vals = [x[1] for x in buf if not np.isnan(x[1])]
            p_mean_60 = float(np.mean(p_vals)) if p_vals else np.nan
            t_mean_60 = float(np.mean(t_vals)) if t_vals else np.nan
            dtemp_15 = (t_vals[-1] - t_vals[-4]) if len(t_vals) >= 4 else 0.0
            dtemp_60 = (t_vals[-1] - t_vals[0]) if len(t_vals) >= 12 else 0.0

            if rid in rk_acc:
                if not np.isnan(pw):
                    rk_acc[rid]["p"].append(pw / 1000.0)
                if not np.isnan(amb):
                    rk_acc[rid]["t"].append(amb)
                if not np.isnan(gpu_t):
                    rk_acc[rid]["g"].append(gpu_t)

            rec: dict[str, Any] = {
                **s,
                "ts": ts_dt,
                "derived_z_norm": float(s.get("z_slot") or 0) / 19.0,
                "derived_power_per_fan_rpm": (pw / max(rpm_avg if not np.isnan(rpm_avg) else 4000.0, 500.0)) if not np.isnan(pw) else np.nan,
                "derived_gpu_power_share": ((gpu_p if not np.isnan(gpu_p) else 0.0) / max(pw if not np.isnan(pw) else 500.0, 1.0)),
                "has_gpu_sensor": int(not np.isnan(gpu_p)),
                "is_server_online": int((not np.isnan(pw) and pw >= 150.0) or (not np.isnan(rpm_avg) and rpm_avg > 100.0)),
                "vertiv_avg_Supply_Air_Temperature": cool_row["vertiv_avg_Supply_Air_Temperature"],
                "vertiv_avg_Fan_Speed": cool_row["vertiv_avg_Fan_Speed"],
                "vertiv_avg_Compressor_Utilization": cool_row["vertiv_avg_Compressor_Utilization"],
                "vertiv_avg_Free_Cooling_Status": cool_row["vertiv_avg_Free_Cooling_Status"],
                "schneider_Temp_mandata_c": cool_row["schneider_Temp_mandata_c"],
                "schneider_Portata_1": cool_row["schneider_Portata_1"],
                "weather_temp_c": cool_row["weather_temp_c"],
                "weather_humidity_pct": cool_row["weather_humidity_pct"],
                "derived_tod_sin": cool_row["tod_sin"],
                "derived_tod_cos": cool_row["tod_cos"],
                "derived_thermal_headroom_c": (amb - cool_row["vertiv_avg_Supply_Air_Temperature"]) if not np.isnan(amb) else np.nan,
                "derived_crac_supply_spread_c": crac_spread,
                "derived_power_mean_60m_w": p_mean_60,
                "derived_temp_mean_60m_c": t_mean_60,
                "derived_dtemp_15m": dtemp_15,
                "derived_dtemp_60m": dtemp_60,
            }
            for u in CRAC_IDS:
                if u in per_unit:
                    rec[f"vertiv_{u}_Supply_Air_Temperature"] = per_unit[u]["sup"]
                    rec[f"vertiv_{u}_Fan_Speed"] = per_unit[u]["fan"]
                    rec[f"vertiv_{u}_Compressor_Utilization"] = per_unit[u]["comp"]
            srv_records.append(rec)

        rk_stats = {}
        for rid, vals in rk_acc.items():
            rk_stats[rid] = {
                "p_kw": float(np.sum(vals["p"])) if vals["p"] else 16.0,
                "t_avg": float(np.mean(vals["t"])) if vals["t"] else 23.5,
                "t_max": float(np.max(vals["t"])) if vals["t"] else 27.5,
                "t_min": float(np.min(vals["t"])) if vals["t"] else 20.0,
                "t_gpu": float(np.max(vals["g"])) if vals["g"] else 50.0,
            }
        for rec in srv_records:
            rs = rk_stats.get(int(rec["rack_id"]))
            if rs:
                rec["derived_rack_total_power_kw"] = rs["p_kw"]
                rec["derived_rack_avg_temp_c"] = rs["t_avg"]
                rec["derived_rack_max_temp_c"] = rs["t_max"]
                rec["derived_rack_z_gradient_c"] = rs["t_max"] - rs["t_min"]
        srv_df = pd.DataFrame(srv_records)
        self.timings.feature_prep_s += time.perf_counter() - t_prep0

        # 1. Model 1 Hotspot Detection
        t1 = time.perf_counter()
        hs_rows = self.hs.predict_frame(srv_df, self.scenario_id)
        self.timings.model1_infer_s += time.perf_counter() - t1
        m1_status = "Running" if self.segment_ticks >= 4 else f"Running (ctx {self.segment_ticks}/4)"

        # 2a. Model 3 Task 1 (Server Anomaly — single-tick ready)
        t2a = time.perf_counter()
        anom_srv_rows = self.ad.score_servers(srv_df, self.scenario_id)
        self.timings.model3_t1_infer_s += time.perf_counter() - t2a
        m3_t1_status = "Running"

        # 2b. Model 3 Task 2 (Plant Residual Anomaly — strictly waits for 6 real contiguous ticks!)
        anom_plant_rows: list[tuple[Any, ...]] = []
        if self.segment_ticks >= self.t2_min_hist:
            t2b = time.perf_counter()
            all_t2 = self.ad.score_cooling_plant(cool_hist, self.scenario_id)
            if all_t2:
                anom_plant_rows = [all_t2[-1]]
            self.timings.model3_t2_infer_s += time.perf_counter() - t2b
            m3_t2_status = "Running"
            t2_state = "done"
        else:
            m3_t2_status = f"Warming up ({self.segment_ticks}/{self.t2_min_hist})"
            t2_state = "skipped"  # matches processing_state_status_check ('pending','done','skipped','error')

        # 3. Active A1 Split RL 16+2 + Safety Shield
        t3 = time.perf_counter()
        hist_ctrl = np.array([
            cool_row["vertiv_avg_Fan_Speed"],
            cool_row["vertiv_avg_Compressor_Utilization"],
            cool_row["vertiv_avg_Free_Cooling_Status"],
            cool_row["schneider_Temp_mandata_c"],
            cool_row["schneider_Portata_1"],
        ], dtype=np.float64)
        p_rack = np.array([rk_stats[r]["p_kw"] for r in RACK_IDS], dtype=np.float64)
        t_avg_r = np.array([rk_stats[r]["t_avg"] for r in RACK_IDS], dtype=np.float64)
        t_max_r = np.array([rk_stats[r]["t_max"] for r in RACK_IDS], dtype=np.float64)
        t_gpu_r = np.array([rk_stats[r]["t_gpu"] for r in RACK_IDS], dtype=np.float64)

        if is_reset:
            self.rl.reset_states({
                "rack_avg_c": t_avg_r, "rack_max_c": t_max_r, "rack_gpu_c": t_gpu_r,
                "t_sup_c": cool_row["vertiv_avg_Supply_Air_Temperature"],
                "t_ret_c": cool_row["vertiv_avg_Return_Air_Temperature"],
                "t_chw_ret_c": cool_row["schneider_Temp_ritorno_c"],
                "t_out_c": cool_row["weather_temp_c"],
                "hist_ctrl_5": hist_ctrl,
            })

        rl_row, rl_info = self.rl.step({
            "ts": ts_dt,
            "rack_power_kw": p_rack,
            "p_it_kw": cool_row["logics_Tot_ict_kw"],
            "t_out_c": cool_row["weather_temp_c"],
            "rh_pct": cool_row["weather_humidity_pct"],
            "tod_sin": cool_row["tod_sin"],
            "tod_cos": cool_row["tod_cos"],
            "hist_ctrl_5": hist_ctrl,
        }, self.scenario_id, dt_hours=step_h)
        self.timings.rl_shield_infer_s += time.perf_counter() - t3

        # Accumulate metrics & energy
        day_str = ts_dt.strftime("%Y-%m-%d")
        self.acc.add_step(
            day_str,
            rl_info["baseline_p_cool_kw"],
            rl_info["optimized_p_cool_kw"],
            rl_info["it_kw"],
            measured_p_cool_kw=cool_row["logics_cooling_power_kw"],
            components_kw=rl_info["components_kw"],
            dt_hours=step_h,
        )

        hs_act = [x for x in hs_rows if x[8]]
        an_s_act = [x for x in anom_srv_rows if x[9]]
        an_p_act = [x for x in anom_plant_rows if x[9]]
        self.hs_rows_total += len(hs_rows)
        self.srv_anom_rows_total += len(anom_srv_rows)
        self.plant_anom_rows_total += len(anom_plant_rows)
        self.hs_active_total += len(hs_act)
        self.srv_anom_active_total += len(an_s_act)
        self.plant_anom_active_total += len(an_p_act)
        self.hs_racks.update(int(x[2]) for x in hs_act)
        self.affected_eq.update(str(x[3]) for x in (an_s_act + an_p_act))
        self.rl_rows_total += 1
        self.shield_cnt += int(rl_info["shield_intervened"])
        self.therm_viol_cnt += int(rl_info["thermal_violations"])
        self.total_viol_cnt += int(rl_info["total_violations"])

        u18 = rl_info["exec_u18"]
        for u_i, uid in enumerate(CRAC_IDS):
            self.crac_exec_log[uid]["fan"].append(float(u18[u_i]))
            self.crac_exec_log[uid]["comp"].append(float(u18[6 + u_i]))
            self.crac_exec_log[uid]["fc"].append(float(u18[12 + u_i]) if u_i < 4 else 0.0)
        self.chw_exec_log["chw_sup_c"].append(float(u18[16]))
        self.chw_exec_log["chw_flow"].append(float(u18[17]))

        # Incremental DB commit per tick via ONE persistent connection so Grafana updates LIVE fast!
        if self.write_to_db:
            tw = time.perf_counter()
            self._commit_ai_rows_persistent(
                hs_rows,
                anom_srv_rows + anom_plant_rows,
                [rl_row],
                [
                    (self.scenario_id, ts_dt, "hotspot_detection", "done", self.hs.model_version, None),
                    (self.scenario_id, ts_dt, "anomaly_task1", "done", self.ad.MODEL_VERSION, None),
                    (self.scenario_id, ts_dt, "anomaly_task2", t2_state, self.ad.MODEL_VERSION,
                     None if t2_state == "done" else f"Warming up ({self.segment_ticks}/{self.t2_min_hist})"),
                    (self.scenario_id, ts_dt, "split_rl_16_2", "done", self.rl.policy_version, None),
                ],
            )
            self.timings.ai_db_write_s += time.perf_counter() - tw

        return {
            "ts": ts_str,
            "m1_status": m1_status,
            "m3_t1_status": m3_t1_status,
            "m3_t2_status": m3_t2_status,
            "rl_status": "Running",
            "hs_active": len(hs_act),
            "srv_anom": len(an_s_act),
            "plant_anom": len(an_p_act),
            "shield_intervened": bool(rl_info["shield_intervened"]),
            "thermal_violations": int(rl_info["thermal_violations"]),
        }

    def _commit_ai_rows_persistent(
        self,
        hs_rows: list[tuple[Any, ...]],
        anom_rows: list[tuple[Any, ...]],
        rl_rows: list[tuple[Any, ...]],
        proc_rows: list[tuple[Any, ...]],
    ) -> None:
        """Write all 4 AI outputs in ONE transaction over a persistent connection (20x faster than 4 TLS connects)."""
        import psycopg
        for attempt in (1, 2):
            try:
                if getattr(self, "_db_conn", None) is None or self._db_conn.closed:
                    self._db_conn = psycopg.connect(db.require_database_url(), autocommit=False, connect_timeout=15)
                conn = self._db_conn
                with conn.cursor() as cur:
                    if hs_rows:
                        cur.executemany(
                            "INSERT INTO hotspot_predictions (scenario_id, ts, rack_id, server_id, horizon_min, "
                            "current_temp_c, pred_temp_c, pred_delta_c, is_hotspot, severity, model_version) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                            "ON CONFLICT (scenario_id, ts, server_id, horizon_min) DO UPDATE SET "
                            "pred_temp_c=EXCLUDED.pred_temp_c, pred_delta_c=EXCLUDED.pred_delta_c, "
                            "is_hotspot=EXCLUDED.is_hotspot, severity=EXCLUDED.severity, model_version=EXCLUDED.model_version;",
                            hs_rows,
                        )
                    if anom_rows:
                        cur.executemany(
                            "INSERT INTO anomaly_predictions (scenario_id, ts, task_name, affected_entity, rack_id, server_id, "
                            "anomaly_score, threshold_warn, threshold_crit, is_anomaly, severity, explanation, top_features, model_version) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) "
                            "ON CONFLICT (scenario_id, ts, task_name, affected_entity) DO UPDATE SET "
                            "anomaly_score=EXCLUDED.anomaly_score, is_anomaly=EXCLUDED.is_anomaly, severity=EXCLUDED.severity, "
                            "explanation=EXCLUDED.explanation, top_features=EXCLUDED.top_features, model_version=EXCLUDED.model_version;",
                            anom_rows,
                        )
                    if rl_rows:
                        cur.executemany(
                            "INSERT INTO rl_decisions (scenario_id, ts, input_state, requested_actions_18, executed_actions_18, "
                            "crac_decisions, chw_decisions, shield_intervened, shield_reasons, pred_next_t_rack_avg_c, "
                            "pred_next_t_rack_max_c, pred_next_t_sup_c, pred_next_t_chw_ret_c, pred_rack_temps_json, "
                            "thermal_violations, total_violations, baseline_p_cool_kw, optimized_p_cool_kw, baseline_cooling_kwh, "
                            "optimized_cooling_kwh, saved_cooling_kwh, saving_pct_step, sim_p_fan_kw_est, sim_p_comp_kw_est, "
                            "sim_p_cdz_kw_est, sim_p_chiller_kw_est, sim_p_pump_kw_est, sim_p_other_kw_est, it_load_kw, policy_version) "
                            "VALUES (%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                            "ON CONFLICT (scenario_id, ts) DO UPDATE SET "
                            "executed_actions_18=EXCLUDED.executed_actions_18, crac_decisions=EXCLUDED.crac_decisions, "
                            "chw_decisions=EXCLUDED.chw_decisions, shield_intervened=EXCLUDED.shield_intervened, "
                            "baseline_cooling_kwh=EXCLUDED.baseline_cooling_kwh, optimized_cooling_kwh=EXCLUDED.optimized_cooling_kwh, "
                            "saved_cooling_kwh=EXCLUDED.saved_cooling_kwh, saving_pct_step=EXCLUDED.saving_pct_step, "
                            "policy_version=EXCLUDED.policy_version;",
                            rl_rows,
                        )
                    if proc_rows:
                        cur.executemany(
                            "INSERT INTO processing_state (scenario_id, ts, model_name, status, model_version, error_message, processed_at) "
                            "VALUES (%s,%s,%s,%s,%s,%s,now()) "
                            "ON CONFLICT (scenario_id, ts, model_name) DO UPDATE SET "
                            "status=EXCLUDED.status, model_version=EXCLUDED.model_version, "
                            "error_message=EXCLUDED.error_message, processed_at=now();",
                            proc_rows,
                        )
                conn.commit()
                return
            except psycopg.OperationalError:
                self.close_db()
                if attempt == 2:
                    raise
            except Exception:
                c = getattr(self, "_db_conn", None)
                if c is not None and not c.closed:
                    c.rollback()
                raise

    def close_db(self) -> None:
        c = getattr(self, "_db_conn", None)
        if c is not None and not c.closed:
            c.close()
        self._db_conn = None

    def build_summary(self) -> dict[str, Any]:
        e_sum = self.acc.summary()
        nom_min = float(np.median(self.step_minutes_seen)) if self.step_minutes_seen else 5.0
        return {
            "scenario_id": self.scenario_id,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "duration_hours": round(float(self.total_dt_hours), 2),
            "nominal_step_minutes": round(nom_min, 1),
            "total_ticks_received": int(self.total_ticks),
            "total_ticks_processed": int(self.rl_rows_total),
            "hotspot_count": self.hs_active_total,
            "affected_racks_hotspot": sorted(self.hs_racks),
            "anomaly_count_server": self.srv_anom_active_total,
            "anomaly_count_plant": self.plant_anom_active_total,
            "affected_equipment_anom": sorted(self.affected_eq),
            "rl_decision_count": self.rl_rows_total,
            "crac_action_stats": {
                uid: {
                    "fan_mean_pct": round(float(np.mean(v["fan"])), 2) if v["fan"] else 0.0,
                    "comp_mean_pct": round(float(np.mean(v["comp"])), 2) if v["comp"] else 0.0,
                    "fc_mean": round(float(np.mean(v["fc"])), 3) if v["fc"] else 0.0,
                }
                for uid, v in self.crac_exec_log.items()
            },
            "chw_control_stats": {
                "chw_sup_mean_c": round(float(np.mean(self.chw_exec_log["chw_sup_c"])), 2) if self.chw_exec_log["chw_sup_c"] else 0.0,
                "chw_sup_min_c": round(float(np.min(self.chw_exec_log["chw_sup_c"])), 2) if self.chw_exec_log["chw_sup_c"] else 0.0,
                "chw_sup_max_c": round(float(np.max(self.chw_exec_log["chw_sup_c"])), 2) if self.chw_exec_log["chw_sup_c"] else 0.0,
                "chw_flow_mean": round(float(np.mean(self.chw_exec_log["chw_flow"])), 1) if self.chw_exec_log["chw_flow"] else 0.0,
            },
            "shield_interventions": self.shield_cnt,
            "thermal_violations": self.therm_viol_cnt,
            "total_violations": self.total_viol_cnt,
            "baseline_cooling_kwh": e_sum["baseline_cooling_kwh"],
            "optimized_cooling_kwh": e_sum["optimized_cooling_kwh"],
            "total_saved_kwh": e_sum["total_saved_kwh"],
            "total_saving_pct": e_sum["total_saving_pct"],
            "energy_accounting": e_sum,
            "daily_savings_json": e_sum["daily_savings"],
            "model_status": {
                "hotspot_detection": {"status": "ok", "version": self.hs.model_version, "rows": self.hs_rows_total},
                "anomaly_task1": {"status": "ok", "version": self.ad.MODEL_VERSION, "rows": self.srv_anom_rows_total},
                "anomaly_task2": {
                    "status": "ok" if self.plant_anom_rows_total > 0 else f"warming_up_min_{self.t2_min_hist}_ticks",
                    "version": self.ad.MODEL_VERSION,
                    "rows": self.plant_anom_rows_total,
                },
                "split_rl_16_2": {
                    "status": "ok",
                    "profile": self.rl.profile_id,
                    "version": self.rl.policy_version,
                    "rows": self.rl_rows_total,
                },
            },
            "stage_timings": self.timings.as_dict(self.total_ticks),
            "processing_status": "completed",
        }


def run_streaming_pipeline(
    scenario_id: str,
    ticks: list[dict[str, Any]],
    broker: str = "hivemq",
    publish_interval_s: float = 0.10,
    write_to_db: bool = True,
    use_mqtt: bool = True,
    max_queue_size: int = 32,
    max_inflight: int = 16,
    on_progress: Callable[[StreamingCounters], None] | None = None,
) -> dict[str, Any]:
    """Run true tick-by-tick streaming pipeline with bounded queue & backpressure."""
    t_start = time.perf_counter()
    counters = StreamingCounters(total_expected=len(ticks), current_status="Loading AI models")
    if on_progress:
        on_progress(counters)

    hs_det = HotspotDetector()
    an_det = AnomalyDetector()
    rl = SplitCRACChillerRL()
    processor = TickByTickAIProcessor(scenario_id, hs_det, an_det, rl, write_to_db=write_to_db)

    work_q: queue.Queue[tuple[dict[str, Any], float] | None] = queue.Queue(maxsize=max_queue_size)
    lock = threading.Lock()
    sent_times: dict[str, float] = {}
    worker_done = threading.Event()
    stop_flag = threading.Event()
    seen_ts: set[str] = set()

    ingestor = TickIngestor(database_url=db.require_database_url(), dry_run=False) if write_to_db else None

    if write_to_db and ticks:
        db.register_scenario(
            scenario_id=scenario_id,
            name=scenario_id,
            description=f"Streaming replay ({len(ticks)} ticks, active A1 Split RL 16+2).",
            expected_ticks=len(ticks),
            start_ts=ticks[0]["ts"],
            end_ts=ticks[-1]["ts"],
            is_simulated=bool(ticks[0].get("is_simulated", False)),
            status="processing",
        )

    def _emit() -> None:
        if on_progress:
            with lock:
                counters.queue_depth = work_q.qsize()
            on_progress(counters)

    def ai_worker() -> None:
        try:
            while True:
                item = work_q.get()
                if item is None:
                    work_q.task_done()
                    break
                payload, recv_ts = item
                try:
                    if write_to_db and ingestor is not None:
                        td0 = time.perf_counter()
                        ingestor.write_tick(payload)
                        processor.timings.telemetry_db_s += time.perf_counter() - td0
                        with lock:
                            counters.stored += 1
                    res = processor.process_tick(payload)
                    with lock:
                        counters.ai_processed += 1
                        counters.rl_decisions += 1
                        counters.hotspot_warnings += res["hs_active"]
                        counters.srv_anomalies += res["srv_anom"]
                        counters.plant_anomalies += res["plant_anom"]
                        counters.shield_interventions += int(res["shield_intervened"])
                        counters.thermal_violations += res["thermal_violations"]
                        counters.sim_time = str(payload["ts"])
                        counters.model1_status = res["m1_status"]
                        counters.model3_t1_status = res["m3_t1_status"]
                        counters.model3_t2_status = res["m3_t2_status"]
                        counters.split_rl_status = res["rl_status"]
                        counters.current_status = "Processing"
                except Exception as exc:
                    with lock:
                        counters.failed += 1
                        if len(counters.errors) < 10:
                            counters.errors.append(f"{payload.get('ts')}: {exc}")
                    log.exception("Tick failed ts=%s: %s", payload.get("ts"), exc)
                finally:
                    work_q.task_done()
                    _emit()
        finally:
            worker_done.set()

    worker = threading.Thread(target=ai_worker, name="see-dc-ai-worker", daemon=True)
    worker.start()

    if use_mqtt:
        profile = get_mqtt_profile(broker=broker, prompt_if_missing=False)
        sub_client = build_mqtt_client(profile)
        connected_evt = threading.Event()
        sub_errors: list[str] = []

        def on_connect(c, userdata, flags, rc, props):
            if rc == 0:
                c.subscribe(profile.topic, qos=profile.qos)
                connected_evt.set()
            else:
                sub_errors.append(f"MQTT connect rc={rc}")

        def on_message(c, userdata, msg):
            recv_t = time.perf_counter()
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
                if not isinstance(payload, dict) or payload.get("scenario_id") != scenario_id:
                    return
                ts_key = str(payload.get("ts"))
                with lock:
                    if ts_key in seen_ts:
                        return  # strict duplicate guard
                    seen_ts.add(ts_key)
                    t_pub = sent_times.pop(ts_key, None)
                    if t_pub is not None:
                        processor.timings.mqtt_transit_s += max(0.0, recv_t - t_pub)
                # Backpressure: blocks paho thread cleanly if AI worker queue is full
                enqueued = False
                while not stop_flag.is_set():
                    try:
                        work_q.put((payload, recv_t), timeout=0.5)
                        enqueued = True
                        break
                    except queue.Full:
                        continue
                if enqueued:
                    with lock:
                        counters.received += 1
            except Exception as exc:
                with lock:
                    counters.failed += 1
                    if len(counters.errors) < 10:
                        counters.errors.append(f"MQTT parse: {exc}")

        sub_client.on_connect = on_connect
        sub_client.on_message = on_message
        sub_client.connect(profile.host, profile.port, keepalive=profile.keepalive)
        sub_client.loop_start()
        if not connected_evt.wait(timeout=15):
            stop_flag.set()
            work_q.put(None)
            worker.join(timeout=5)
            sub_client.loop_stop()
            sub_client.disconnect()
            if ingestor:
                ingestor.close()
            raise RuntimeError(f"Timed out connecting to MQTT broker [{profile.name}] {profile.host}:{profile.port}")

        time.sleep(0.4)
        pub_client = build_pub_client(profile, suffix="stream")
        pub_client.connect(profile.host, profile.port, keepalive=profile.keepalive)
        pub_client.loop_start()

        try:
            counters.current_status = f"Streaming via MQTT [{profile.name}]"
            _emit()
            for i, tick in enumerate(ticks, start=1):
                # Publisher-side backpressure: never flood MQTT broker ahead of DB/AI consumer!
                while True:
                    with lock:
                        inflight = counters.published - (counters.ai_processed + counters.failed)
                    if inflight < max_inflight:
                        break
                    time.sleep(0.05)

                parse_tick(tick)
                ts_key = str(tick["ts"])
                body = json.dumps(tick)
                tp0 = time.perf_counter()
                with lock:
                    sent_times[ts_key] = tp0
                info = pub_client.publish(profile.topic, body, qos=profile.qos)
                info.wait_for_publish(timeout=15)
                processor.timings.mqtt_publish_s += time.perf_counter() - tp0
                with lock:
                    counters.published += 1
                _emit()
                if publish_interval_s > 0 and i < len(ticks):
                    time.sleep(publish_interval_s)

            # Wait up to 60 s for final in-flight ticks (<= max_inflight) to arrive over MQTT
            deadline = time.time() + 60.0
            while time.time() < deadline:
                with lock:
                    if counters.received >= len(ticks):
                        break
                time.sleep(0.1)
        finally:
            stop_flag.set()
            pub_client.loop_stop()
            pub_client.disconnect()
            sub_client.loop_stop()
            sub_client.disconnect()
    else:
        counters.current_status = "Streaming locally (no MQTT)"
        _emit()
        for i, tick in enumerate(ticks, start=1):
            parse_tick(tick)
            t_now = time.perf_counter()
            with lock:
                counters.published += 1
                counters.received += 1
            work_q.put((tick, t_now))  # blocks when queue full (backpressure)
            _emit()
            if publish_interval_s > 0 and i < len(ticks):
                time.sleep(publish_interval_s)

    # Flush worker queue and wait for final tick commit
    work_q.put(None)
    work_q.join()
    worker_done.wait(timeout=30)
    if ingestor:
        ingestor.close()
    processor.close_db()

    processor.timings.total_wall_s = time.perf_counter() - t_start
    summary = processor.build_summary()
    summary["counters"] = {
        "expected": counters.total_expected,
        "published": counters.published,
        "received": counters.received,
        "stored": counters.stored,
        "ai_processed": counters.ai_processed,
        "rl_decisions": counters.rl_decisions,
        "failed": counters.failed,
        "errors": counters.errors,
    }
    summary["broker"] = broker if use_mqtt else "none"
    summary["write_to_db"] = write_to_db

    if write_to_db:
        db.upsert_scenario_summary(summary)
        db.register_scenario(
            scenario_id=scenario_id,
            name=scenario_id,
            description=f"Streaming replay ({summary['duration_hours']} h, {summary['nominal_step_minutes']:.0f} min/tick).",
            expected_ticks=counters.total_expected,
            start_ts=summary["start_ts"],
            end_ts=summary["end_ts"],
            is_simulated=processor.is_simulated,
            status="completed" if counters.failed == 0 and counters.ai_processed == counters.total_expected else "failed",
        )

    counters.current_status = "Completed" if counters.failed == 0 else f"Completed ({counters.failed} failed)"
    _emit()
    return summary
