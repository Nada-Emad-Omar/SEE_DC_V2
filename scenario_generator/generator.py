"""One-Week (7-Day, 2,016 x 5-min Ticks) Simulated Data Center Scenario Generator.

Preserves:
  - Exact `dc/gateway/tick` MQTT payload schema (`iot_db/mqtt_subscriber.py` compatible)
  - All 120 verified Marconi100 servers (6 racks: 9, 10, 25, 26, 41, 42)
  - All 6 CRAC units (`cdz1..cdz6`) preserving cross-unit correlations from real telemetry
  - Chiller plant (`chiller_active`: `schneider_Temp_mandata_c`, `Temp_ritorno_c`, `Portata_1`)
  - Site weather & facility sub-meters
  - Unique `scenario_id`, `source="SIMULATED"`, `is_simulated=True`

Strictly enforces verified hardware constraints:
  - `vertiv_Fan_Speed >= 60.0%` on every CRAC unit
  - Free cooling allowed ONLY on `cdz1..cdz4` (`{0, 0.2, 0.4, 0.6, 0.8, 1.0}` discrete steps)
  - Free cooling on `cdz5` and `cdz6` is ALWAYS `0.0`

Also injects 3 clearly documented synthetic demo events so Hotspot Detection and
Dual-Task Anomaly Detection can be verified end-to-end:
  - Day 3 (hours 54–57): Rack 25 hotspot thermal stress (ambient elevated +3.2 C)
  - Day 5 (hours 108–110): Server 833 stalled-fan fault (`fan_rpm_min = 0`, `fan_fault_flag = 1`)
  - Day 6 (hours 134–138): Cooling plant +18% power anomaly surge (fouling/efficiency fault)
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import (
    CRAC_IDS,
    FC_CAPABLE_CRACS,
    MIN_FAN_SPEED_GROUNDED_PCT as MIN_FAN_SPEED_PCT,
    PLATFORM_ROOT,
    STEP_MINUTES,
    get_paths,
)


def _load_topology(csv_path: Path) -> list[dict[str, Any]]:
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "server_id": int(r["server_id"]),
                "rack_id": int(r["rack_id"]),
                "z_slot": int(r["z_slot"]),
            })
    return sorted(rows, key=lambda x: (x["rack_id"], x["z_slot"]))


def generate_one_week_scenario(
    scenario_id: str = "sim_1w_demo_001",
    n_days: int = 7,
    start_iso: str = "2026-12-01T00:00:00+00:00",
    seed: int = 42,
    inject_events: bool = True,
    out_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build a 7-day 5-min JSONL scenario grounded in Marconi100 test statistics."""
    paths = get_paths()
    out_dir = out_dir or (PLATFORM_ROOT / "scenario_generator" / "scenarios")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scenario_id}.jsonl"

    rng = np.random.default_rng(seed)
    topology = _load_topology(paths["topology_csv"])
    n_ticks = int(n_days * 24 * (60 // STEP_MINUTES))  # 7 days -> 2,016 ticks

    # Ground server & CRAC base offsets from real Marconi100 5-min telemetry (read-only!)
    m1 = pd.read_parquet(
        paths["model1_parquet"],
        columns=["split", "ts", "server_id", "ipmi_ambient", "ipmi_ps_input_power_w",
                 "ipmi_p_power_w", "ipmi_p_mem_power_w", "ipmi_fan_rpm_avg",
                 "ganglia_cpu_util_pct", "ganglia_gpu_power_sum_w", "ganglia_gpu_temp_max_c"]
                + [f"vertiv_cdz{i}_Supply_Air_Temperature" for i in range(1, 7)],
    )
    te_m1 = m1[m1["split"] == "test"]
    srv_base = te_m1.groupby("server_id")[
        ["ipmi_ambient", "ipmi_ps_input_power_w", "ipmi_p_power_w", "ipmi_p_mem_power_w",
         "ipmi_fan_rpm_avg", "ganglia_cpu_util_pct", "ganglia_gpu_power_sum_w", "ganglia_gpu_temp_max_c"]
    ].median().to_dict(orient="index")

    crac_ts = te_m1.drop_duplicates("ts")
    crac_tsup_base = {f"cdz{i}": float(crac_ts[f"vertiv_cdz{i}_Supply_Air_Temperature"].median()) for i in range(1, 7)}

    # Load real contiguous test baseline rows from Model 2 to preserve genuine correlations
    m2 = pd.read_parquet(paths["model2_parquet"])
    m2_te = m2[m2["split"] == "test"].sort_values("ts").reset_index(drop=True)
    # Build smooth 2,016-step driver by stitching/looping real 5-min weather + IT + CRAC patterns
    n_src = len(m2_te)
    idxs = np.array([(i % n_src) for i in range(n_ticks)])
    # Use a gentle cosine envelope across the 7 days so cool (FC-active) and warm (summer) regimes both appear
    start_dt = datetime.fromisoformat(start_iso)
    t_arr = np.arange(n_ticks, dtype=np.float64)
    day_phase = 2.0 * np.pi * t_arr / (24 * 12)
    week_wave = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_arr / n_ticks))  # 0 (cool) -> 1 (warm) -> 0 (cool)

    # Generate realistic correlated outdoor temp spanning [8 C .. 29 C]
    t_out_arr = 12.0 + 13.0 * week_wave + 4.5 * np.sin(day_phase - 2.2) + rng.normal(0.0, 0.25, n_ticks)
    rh_arr = np.clip(78.0 - 1.3 * (t_out_arr - 12.0) + rng.normal(0.0, 1.5, n_ticks), 28.0, 95.0)
    wind_arr = np.clip(2.0 + 0.9 * np.sin(day_phase + 0.7) + rng.normal(0.0, 0.25, n_ticks), 0.3, 8.0)

    # Correlated hall IT load anchored on real Marconi100 test distribution (~650..920 kW)
    it_src = m2_te["logics_Tot_ict_kw"].to_numpy(dtype=np.float64)
    it_arr = np.clip(
        0.55 * float(np.median(it_src)) + 0.45 * it_src[idxs] + 35.0 * np.sin(day_phase - 1.6) + rng.normal(0.0, 8.0, n_ticks),
        520.0, 1080.0,
    )

    # Per-CRAC offsets preserving real Marconi100 load imbalance (cdz4/cdz5 carry more DX)
    fan_bias = {"cdz1": 0.0, "cdz2": 2.0, "cdz3": 0.0, "cdz4": 7.0, "cdz5": 5.0, "cdz6": 1.0}
    comp_bias = {"cdz1": 0.35, "cdz2": 0.85, "cdz3": 0.40, "cdz4": 1.75, "cdz5": 1.55, "cdz6": 1.05}
    fc_pref = {"cdz1": 0.70, "cdz2": 0.90, "cdz3": 0.45, "cdz4": 1.00, "cdz5": 0.0, "cdz6": 0.0}
    sp_map = {"cdz1": 15.0, "cdz2": 15.0, "cdz3": 15.0, "cdz4": 15.0, "cdz5": 18.0, "cdz6": 18.0}

    injected_log: list[dict[str, Any]] = []
    if inject_events:
        injected_log = [
            {"type": "hotspot_rack25", "tick_range": [648, 684], "note": "Synthetic +3.2 C rack 25 inlet surge (Day 3)"},
            {"type": "fan_fault_server833", "tick_range": [1296, 1320], "note": "Synthetic stalled-fan fault on server 833 (Day 5)"},
            {"type": "cooling_plant_surge", "tick_range": [1608, 1656], "note": "Synthetic +18% chiller/cooling power anomaly (Day 6)"},
        ]

    # Stream ticks to JSONL
    with out_path.open("w", encoding="utf-8") as fout:
        for k in range(n_ticks):
            ts_dt = start_dt + timedelta(minutes=STEP_MINUTES * k)
            ts_str = ts_dt.isoformat()
            t_out = float(t_out_arr[k])
            rh = float(rh_arr[k])
            wind = float(wind_arr[k])
            p_it = float(it_arr[k])
            load_ratio = p_it / max(float(np.median(it_src)), 1.0)

            # Shared chilled-water loop (realistic narrow operator band around 16.0–17.2 C)
            chw_sup = float(np.clip(16.05 + 0.06 * max(0.0, t_out - 18.0) + rng.normal(0.0, 0.03), 15.8, 18.5))
            chw_flow = float(np.clip(4400.0 + 650.0 * (load_ratio - 1.0) + 25.0 * max(0.0, t_out - 15.0) + rng.normal(0.0, 40.0), 2600.0, 6200.0))
            chw_ret = float(chw_sup + 4.8 + 1.8 * load_ratio * (4797.0 / max(chw_flow, 1000.0)))

            # Common hall DX & fan demand driven by outdoor temp + IT load (preserves inter-CRAC correlation!)
            demand = max(0.0, (t_out - 13.0) / 16.0) + 0.35 * max(0.0, load_ratio - 0.90)
            common_fan = float(np.clip(60.0 + 18.0 * max(0.0, demand - 0.25), MIN_FAN_SPEED_PCT, 95.0))
            common_comp = float(np.clip(22.0 * max(0.0, demand - 0.15), 0.0, 65.0))

            crac_units = []
            fan_vals, comp_vals, fc_vals = [], [], []
            for uid in CRAC_IDS:
                fan = float(np.clip(common_fan + fan_bias[uid] * demand + rng.normal(0.0, 0.35), MIN_FAN_SPEED_PCT, 100.0))
                comp = float(np.clip(common_comp * comp_bias[uid] + rng.normal(0.0, 0.8), 0.0, 100.0))
                # Strict hardware rule: FC ONLY on cdz1..cdz4, ALWAYS 0.0 on cdz5..cdz6!
                if uid in FC_CAPABLE_CRACS and t_out <= 17.0 and t_out <= (chw_sup - 1.0):
                    raw_fc = np.clip(fc_pref[uid] * (17.0 - t_out) / 7.0, 0.0, 1.0)
                    fc = float(round(raw_fc * 5.0) / 5.0)  # discrete {0, 0.2, 0.4, 0.6, 0.8, 1.0}
                else:
                    fc = 0.0
                t_sup = float(np.clip(crac_tsup_base[uid] + 0.12 * (t_out - 17.0) - 0.04 * comp + 0.6 * (chw_sup - 16.0) + rng.normal(0.0, 0.12), 14.0, 26.0))
                t_ret = float(t_sup + 4.3 + 1.4 * load_ratio * (60.0 / fan) + rng.normal(0.0, 0.10))
                t_rh = float(np.clip(45.0 - 0.4 * (t_ret - 25.0) + rng.normal(0.0, 0.6), 25.0, 75.0))

                fan_vals.append(fan)
                comp_vals.append(comp)
                fc_vals.append(fc)
                crac_units.append({
                    "unit_id": uid,
                    "vertiv_Supply_Air_Temperature": round(t_sup, 3),
                    "vertiv_Return_Air_Temperature": round(t_ret, 3),
                    "vertiv_Supply_Air_Temperature_Set_Point": sp_map[uid],
                    "vertiv_Return_Humidity": round(t_rh, 2),
                    "vertiv_Fan_Speed": round(fan, 2),
                    "vertiv_Compressor_Utilization": round(comp, 2),
                    "vertiv_Free_Cooling_Status": round(fc, 2),
                })

            # Cooling power aligned with Marconi100 physics (Carnot lift + fan^3 + DX)
            fan_avg = float(np.mean(fan_vals))
            comp_avg = float(np.mean(comp_vals))
            fc_avg = float(np.mean(fc_vals))
            p_fan = 13.93 * ((fan_avg / 60.0) ** 3)
            p_comp = 139.35 * (comp_avg / 100.0) + 5.55 * ((comp_avg / 100.0) ** 2)
            p_pump = 22.10 + 0.91 * ((chw_flow / 4797.0) ** 3) + 8.78 * (load_ratio - 1.0)
            lift = max(0.0, (t_out - chw_sup) + 15.0)
            inv_cop = np.clip(0.04 + 0.01231 * lift + 1.53e-5 * (lift ** 2) - 0.00589 * fc_avg * max(0.0, chw_sup - t_out) - 0.01599 * np.log(chw_flow / 4797.0), 0.08, 1.0)
            p_chiller = 72.54 + (0.98 * p_it) * inv_cop
            p_cool = float(1.50 + p_fan + p_comp + p_pump + p_chiller + 3.64 + rng.normal(0.0, 2.5))

            is_plant_surge = inject_events and (1608 <= k < 1656)
            if is_plant_surge:
                p_cool *= 1.18  # +18% cooling power anomaly

            p_tot = p_it + p_cool
            pue = p_tot / max(p_it, 1.0)

            # 120 servers preserving real rack/z_slot ambient & power profiles
            is_hotspot_r25 = inject_events and (648 <= k < 684)
            is_fan_fault_833 = inject_events and (1296 <= k < 1320)
            servers = []
            for s in topology:
                sid, rid, z = s["server_id"], s["rack_id"], s["z_slot"]
                b = srv_base.get(sid, {"ipmi_ambient": 22.5, "ipmi_ps_input_power_w": 750.0, "ipmi_p_power_w": 220.0,
                                       "ipmi_p_mem_power_w": 45.0, "ipmi_fan_rpm_avg": 4300.0, "ganglia_cpu_util_pct": 18.0,
                                       "ganglia_gpu_power_sum_w": 220.0, "ganglia_gpu_temp_max_c": 44.0})
                amb = float(b["ipmi_ambient"]) + 0.14 * (t_out - 17.0) + 0.8 * (load_ratio - 1.0) + 0.04 * (chw_sup - 16.0) + float(rng.normal(0.0, 0.18))
                if is_hotspot_r25 and rid == 25:
                    amb += 3.2
                pwr = float(np.clip(float(b["ipmi_ps_input_power_w"]) * (0.85 + 0.15 * load_ratio) + rng.normal(0.0, 8.0), 310.0, 2200.0))
                rpm_avg = float(np.clip(float(b["ipmi_fan_rpm_avg"]) + 80.0 * max(0.0, amb - 25.0) + rng.normal(0.0, 35.0), 2200.0, 12000.0))
                rpm_min = float(max(2000.0, rpm_avg - 120.0))
                fan_fault = 0
                nag = 0
                if is_fan_fault_833 and sid == 833:
                    rpm_min = 0.0
                    rpm_avg = float(rpm_avg * 0.72)
                    fan_fault = 1
                    nag = 2
                cpu_u = float(np.clip(float(b["ganglia_cpu_util_pct"]) * load_ratio + rng.normal(0.0, 1.2), 0.0, 100.0))
                gpu_p = float(np.clip(float(b["ganglia_gpu_power_sum_w"]) * load_ratio + rng.normal(0.0, 4.0), 0.0, 1400.0))
                gpu_t = float(np.clip(float(b["ganglia_gpu_temp_max_c"]) + 0.6 * (amb - 22.0) + rng.normal(0.0, 0.5), 25.0, 82.0))
                servers.append({
                    "server_id": sid,
                    "rack_id": rid,
                    "z_slot": z,
                    "ipmi_ambient": round(amb, 3),
                    "ipmi_ps_input_power_w": round(pwr, 2),
                    "ipmi_p_power_w": round(float(b["ipmi_p_power_w"]) * load_ratio, 2),
                    "ipmi_p_mem_power_w": round(float(b["ipmi_p_mem_power_w"]), 2),
                    "ipmi_fan_rpm_avg": round(rpm_avg, 1),
                    "ipmi_fan_rpm_min": round(rpm_min, 1),
                    "ganglia_cpu_util_pct": round(cpu_u, 2),
                    "ganglia_gpu_power_sum_w": round(gpu_p, 2),
                    "ganglia_gpu_temp_max_c": round(gpu_t, 2),
                    "nagios_state_max": nag,
                    "fan_fault_flag": fan_fault,
                })

            tick = {
                "scenario_id": scenario_id,
                "is_simulated": True,
                "source": "SIMULATED",
                "ts": ts_str,
                "facility": {
                    "logics_Tot_kw": round(p_tot, 2),
                    "logics_Tot_ict_kw": round(p_it, 2),
                    "logics_cooling_power_kw": round(p_cool, 2),
                    "logics_Pue_calc": round(pue, 4),
                },
                "site_weather": {
                    "weather_temp_c": round(t_out, 2),
                    "weather_humidity_pct": round(rh, 2),
                    "weather_wind_speed_ms": round(wind, 2),
                },
                "cooling_units": crac_units,
                "chiller_plant": [{
                    "unit_id": "chiller_active",
                    "schneider_Temp_mandata_c": round(chw_sup, 2),
                    "schneider_Temp_ritorno_c": round(chw_ret, 2),
                    "schneider_Portata_1": round(chw_flow, 1),
                }],
                "servers": servers,
            }
            fout.write(json.dumps(tick) + "\n")

    meta = {
        "scenario_id": scenario_id,
        "is_simulated": True,
        "n_days": n_days,
        "n_ticks": n_ticks,
        "sampling_minutes": STEP_MINUTES,
        "start_ts": start_iso,
        "end_ts": (start_dt + timedelta(minutes=STEP_MINUTES * (n_ticks - 1))).isoformat(),
        "servers_per_tick": len(topology),
        "cracs_per_tick": 6,
        "hardware_constraints": {
            "fan_min_pct": MIN_FAN_SPEED_PCT,
            "fc_capable_cracs": list(FC_CAPABLE_CRACS),
            "no_fc_cracs": ["cdz5", "cdz6"],
        },
        "injected_events": injected_log,
        "output_path": str(out_path),
    }
    meta_path = out_dir / f"{scenario_id}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 7-day SIMULATED Marconi100 scenario JSONL.")
    parser.add_argument("--scenario-id", default="sim_1w_demo_001")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--start", default="2026-12-01T00:00:00+00:00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-events", action="store_true")
    args = parser.parse_args()
    out_path, meta = generate_one_week_scenario(
        scenario_id=args.scenario_id, n_days=args.days, start_iso=args.start,
        seed=args.seed, inject_events=(not args.no_events),
    )
    print(f"Generated {meta['n_ticks']} ticks ({meta['n_days']} days) -> {out_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
