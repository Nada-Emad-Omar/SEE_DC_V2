"""Standalone Active A1 Split RL (16+2) + Safety Shield + Physics Sim v2 runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config.settings import CHW_CKPT, CRAC_CKPT, PHYSICS_DIR, PHYSICS_PARAMS, PROFILE_CFG, STEP_HOURS


def _load_physics_modules(phys_dir: Path):
    phys_str = str(phys_dir)
    saved_cfg = sys.modules.get("config")
    saved_sub = {k: v for k, v in sys.modules.items() if k.startswith("config.")}
    try:
        spec = importlib.util.spec_from_file_location("config", phys_dir / "config.py")
        assert spec is not None and spec.loader is not None
        phys_cfg = importlib.util.module_from_spec(spec)
        sys.modules["config"] = phys_cfg
        spec.loader.exec_module(phys_cfg)
        if phys_str not in sys.path:
            sys.path.insert(0, phys_str)
        import controllers as phys_controllers  # type: ignore
        import safety_shield as phys_shield  # type: ignore
        import simulator as phys_sim  # type: ignore

        return phys_cfg, phys_controllers, phys_shield, phys_sim
    finally:
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        else:
            sys.modules.pop("config", None)
        sys.modules.update(saved_sub)


def evaluate_a1_on_frame(sub: pd.DataFrame) -> dict[str, Any]:
    """Run frozen A1 Split RL 16+2 vs historical baseline over identical timestamps."""
    for p in (CRAC_CKPT, CHW_CKPT, PROFILE_CFG, PHYSICS_PARAMS):
        if not p.exists():
            raise FileNotFoundError(f"Required A1 RL asset missing: {p}")

    cfg = json.loads(PROFILE_CFG.read_text(encoding="utf-8"))
    hc = cfg["hardware_constraints"]
    phys_cfg, phys_ctrl, phys_shield, phys_sim = _load_physics_modules(PHYSICS_DIR)

    limits = phys_cfg.HardLimits(
        fan_min_pct=float(hc["fan_min_pct"]),
        fan_max_pct=float(hc.get("fan_max_pct", 100.0)),
        comp_min_pct=float(hc.get("comp_min_pct", 0.0)),
        comp_max_pct=float(hc.get("comp_max_pct", 100.0)),
        fc_min=0.0,
        fc_max=float(hc["fc_hall_max"]),
        chw_sup_min_c=float(hc.get("chw_sup_min_c", 15.0)),
        chw_sup_max_c=float(hc.get("chw_sup_max_c", 22.0)),
        chw_flow_min_raw=float(hc.get("chw_flow_min_raw", 2000.0)),
        chw_flow_max_raw=float(hc.get("chw_flow_max_raw", 7000.0)),
        fc_max_outdoor_c=float(hc.get("fc_max_outdoor_c", 18.0)),
        fc_min_approach_c=float(hc.get("fc_min_approach_c", 1.0)),
        rack_max_hard_c=float(hc.get("rack_max_hard_c", 32.0)),
        rack_avg_max_c=float(hc.get("rack_avg_max_c", 29.0)),
        gpu_max_hard_c=float(hc.get("gpu_max_hard_c", 85.0)),
    )
    sim = phys_sim.DataCenterPhysicsSimulator.load(PHYSICS_PARAMS)
    shield = phys_shield.SafetyShield(
        sim,
        limits=limits,
        temp_margin_c=float(hc.get("temp_margin_c", 0.25)),
        lookahead_steps=int(hc.get("lookahead_steps", 3)),
    )

    dc = np.load(CRAC_CKPT)
    dh = np.load(CHW_CKPT)
    pol_crac = phys_ctrl.PolicyMLP(dc["W1"].shape[0], dc["W1"].shape[1], dc["W3"].shape[1], seed=0)
    pol_crac.load(CRAC_CKPT)
    pol_chw = phys_ctrl.PolicyMLP(dh["W1"].shape[0], dh["W1"].shape[1], dh["W3"].shape[1], seed=0)
    pol_chw.load(CHW_CKPT)

    fan_min = float(hc["fan_min_pct"])
    pu_lo = np.array([fan_min] * 6 + [0.0] * 6 + [0.0] * 4 + [15.0, 2000.0], dtype=np.float64)
    pu_hi = np.array([100.0] * 6 + [100.0] * 6 + [1.0] * 4 + [22.0, 7000.0], dtype=np.float64)

    ts_dt = pd.to_datetime(sub["ts"], utc=True)
    diffs_s = ts_dt.diff().dt.total_seconds().to_numpy(dtype=float)

    base_state = opt_state = prev_ctrl = None
    records: list[dict[str, Any]] = []
    shield_cnt = therm_viols = 0

    for i in range(len(sub)):
        r = sub.iloc[i]
        is_reset = (i == 0) or np.isnan(diffs_s[i]) or diffs_s[i] <= 0 or diffs_s[i] > 3600.0
        dt_h = STEP_HOURS if is_reset else float(diffs_s[i]) / 3600.0
        hist = np.array([
            float(r["vertiv_avg_Fan_Speed"]),
            float(r["vertiv_avg_Compressor_Utilization"]),
            float(r["vertiv_avg_Free_Cooling_Status"]),
            float(r["schneider_Temp_mandata_c"]),
            float(r["schneider_Portata_1"]),
        ], dtype=np.float64)
        p_it = float(r["logics_Tot_ict_kw"])
        p_rack = np.full(6, p_it / 48.0, dtype=np.float64)
        t_out = float(r["weather_temp_c"])
        rh = float(r["weather_humidity_pct"])
        mins = ts_dt.iloc[i].hour * 60 + ts_dt.iloc[i].minute
        tod_s, tod_c = float(np.sin(2.0 * np.pi * mins / 1440.0)), float(np.cos(2.0 * np.pi * mins / 1440.0))

        if is_reset:
            s = phys_sim.SimState(
                t_rack_avg_c=np.full(6, 23.5),
                t_rack_max_c=np.full(6, 27.5),
                t_rack_gpu_c=np.full(6, 52.0),
                t_sup_c=float(r["vertiv_avg_Supply_Air_Temperature"]),
                t_ret_c=float(r["vertiv_avg_Return_Air_Temperature"]),
                t_chw_ret_c=float(r["schneider_Temp_ritorno_c"]),
            )
            base_state, opt_state = s.copy(), s.copy()
            lo, hi = limits.action_lo(), limits.action_hi()
            prev_ctrl = np.clip(hist, lo, hi)
            if t_out > limits.fc_max_outdoor_c or t_out > prev_ctrl[3] - limits.fc_min_approach_c:
                prev_ctrl[2] = 0.0

        obs = phys_ctrl.build_rich_obs(opt_state, prev_ctrl, p_it, p_rack, t_out, rh, tod_s, tod_c, 1.0)
        a_c = np.clip(pol_crac.forward(obs), -1.0, 1.0)
        a_h = np.clip(pol_chw.forward(obs), -1.0, 1.0)
        u18 = np.concatenate([
            pu_lo[:16] + 0.5 * (a_c + 1.0) * (pu_hi[:16] - pu_lo[:16]),
            pu_lo[16:18] + 0.5 * (a_h + 1.0) * (pu_hi[16:18] - pu_lo[16:18]),
        ])
        hall_req = np.array([
            float(np.mean(u18[0:6])),
            float(np.mean(u18[6:12])),
            float(np.sum(u18[12:16]) / 6.0),
            float(u18[16]),
            float(u18[17]),
        ])
        dec = shield.filter(hall_req, prev_ctrl, opt_state, p_rack, p_it, t_out, 1.0)
        hall_exec = dec.safe_action

        base_out = sim.step(base_state, p_rack, p_it, hist, t_out, 1.0)
        opt_out = sim.step(opt_state, p_rack, p_it, hall_exec, t_out, 1.0)
        viols = phys_shield.check_step_violations(opt_out.state, hall_exec, prev_ctrl, t_out, limits)
        n_therm = sum(
            1
            for v in viols
            if v["constraint"] in ("rack_max_temp", "rack_avg_temp", "gpu_max_temp", "supply_air_high", "supply_air_low")
        )

        base_state, opt_state, prev_ctrl = base_out.state, opt_out.state, hall_exec
        shield_cnt += int(dec.intervened)
        therm_viols += int(n_therm)

        b_kwh = float(base_out.p_cool_total_kw) * dt_h
        o_kwh = float(opt_out.p_cool_total_kw) * dt_h
        records.append({
            "ts": ts_dt.iloc[i],
            "it_kw": p_it,
            "weather_temp_c": t_out,
            "base_kw": float(base_out.p_cool_total_kw),
            "opt_kw": float(opt_out.p_cool_total_kw),
            "base_kwh": b_kwh,
            "opt_kwh": o_kwh,
            "saved_kwh": b_kwh - o_kwh,
            "base_tmax_c": float(np.max(base_out.state.t_rack_max_c)),
            "t_max_c": float(np.max(opt_out.state.t_rack_max_c)),
            "t_avg_c": float(np.mean(opt_out.state.t_rack_avg_c)),
            "t_sup_c": float(opt_out.state.t_sup_c),
            "t_ret_c": float(opt_out.state.t_ret_c),
            "shield_intervened": bool(dec.intervened),
            "shield_reasons": "|".join(dec.reasons),
            "fan_pct": float(hall_exec[0]),
            "base_fan_pct": float(hist[0]),
            "comp_pct": float(hall_exec[1]),
            "base_comp_pct": float(hist[1]),
            "fc_frac": float(hall_exec[2]),
            "base_fc_frac": float(hist[2]),
            "chw_sup_c": float(hall_exec[3]),
            "base_chw_sup_c": float(hist[3]),
            "chw_flow": float(hall_exec[4]),
            "base_chw_flow": float(hist[4]),
        })

    out_df = pd.DataFrame(records)
    b_tot = float(out_df["base_kwh"].sum())
    o_tot = float(out_df["opt_kwh"].sum())
    s_tot = b_tot - o_tot
    return {
        "df": out_df,
        "policy_version": cfg["policy_version"],
        "ticks": len(out_df),
        "hours": round(len(out_df) * STEP_HOURS, 2),
        "gaps": int(np.sum((~np.isnan(diffs_s)) & (diffs_s > 300.0))),
        "base_kwh": b_tot,
        "opt_kwh": o_tot,
        "saved_kwh": s_tot,
        "saving_pct": (100.0 * s_tot / b_tot) if b_tot > 0 else 0.0,
        "peak_tmax_c": float(out_df["t_max_c"].max()) if len(out_df) else 0.0,
        "mean_tmax_c": float(out_df["t_max_c"].mean()) if len(out_df) else 0.0,
        "mean_it_kw": float(out_df["it_kw"].mean()) if len(out_df) else 0.0,
        "shield_interventions": shield_cnt,
        "thermal_violations": therm_viols,
    }
