"""Split CRAC + Chiller RL (16+2 Actions) Integration Adapter.

ACTIVE DEFAULT PROFILE: `active_a1_11_55` (ASHRAE TC 9.9 Class A1)
  - Checkpoints:
      models/split_rl_optimization/checkpoints/active_a1_11_55/pol_split_a1_32c_fc4_crac16.npz
      models/split_rl_optimization/checkpoints/active_a1_11_55/pol_split_a1_32c_fc4_chw2.npz
  - Verified unseen test (281.17 h, Physics Sim v2, Sim-vs-Sim):
      Baseline 84,194.9 kWh -> A1 Split RL 74,468.1 kWh (+9,726.8 kWh saved, +11.55%)
      Peak T_max = 31.74 C | Thermal violations = 0 | Fan >= 45% | FC <= 4/6 (cdz5-6 == 0)

ARCHIVED / BENCHMARKED PROFILES (metrics preserved in docs/audit_max_rl/):
  - Co-Trained Grounded (+7.33%, fan >= 60%, FC <= 4/6, T <= 30 C)
  - Future Infrastructure Retrofit (+11.96%, FC = 6/6 — NOT deployed; CDZ5-6 lack FC HW)
  - Legacy Non-Co-Trained Split (+5.68%)

Self-contained: loads Physics Simulator v2 and Safety Shield directly from vendored
`models/split_rl_optimization/physics_v2/` so teammates can run from a clean clone.

SIMULATION / DECISION-SUPPORT ONLY — NEVER issues real BMS write commands!
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import ACTIVE_RL_PROFILE, CRAC_IDS, RACK_IDS, STEP_HOURS, get_paths

POLICY_VERSION = "split_crac_chiller_16_2_a1_32c_fc4_v1"

# Active A1 18-action bounds (kept at module level for backward compatibility)
PU_LO = np.array([45.0] * 6 + [0.0] * 6 + [0.0] * 4 + [15.0, 2000.0], dtype=np.float64)
PU_HI = np.array([100.0] * 6 + [100.0] * 6 + [1.0] * 4 + [22.0, 7000.0], dtype=np.float64)


def _import_physics_modules(phys_dir: Path):
    """Safely load vendored physics_v2 modules without colliding with SEE_DC_Platform/config package."""
    phys_str = str(phys_dir)
    saved_config = sys.modules.get("config")
    saved_config_sub = {k: v for k, v in sys.modules.items() if k.startswith("config.")}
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
        if saved_config is not None:
            sys.modules["config"] = saved_config
        else:
            sys.modules.pop("config", None)
        sys.modules.update(saved_config_sub)


def _load_profile_config(profile: str) -> tuple[Path, dict[str, Any]]:
    paths = get_paths()
    ckpt_root = paths["rl_checkpoints_root"]
    profile_dir = ckpt_root / profile
    cfg_path = profile_dir / "profile_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"RL profile config not found: {cfg_path}. "
            "This slimmed repo bundles only the active default profile 'active_a1_11_55'."
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return profile_dir, cfg


class SplitCRACChillerRL:
    """Split CRAC (16-act) + Chiller (2-act) policy controller with Safety Shield."""

    def __init__(
        self,
        profile: str | None = None,
        allow_hypothetical_retrofit: bool = False,
    ) -> None:
        selected = profile or ACTIVE_RL_PROFILE
        profile_dir, cfg = _load_profile_config(selected)
        if not cfg.get("active_allowed", False) and not allow_hypothetical_retrofit:
            raise ValueError(
                f"RL profile '{selected}' ({cfg.get('status')}) is NOT allowed as the active controller "
                "because CDZ5–6 do not currently support free cooling. Use 'active_a1_11_55' (default) "
                "or archived 'archive_grounded_7_33'."
            )

        self.profile_id: str = cfg["profile_id"]
        self.profile_config: dict[str, Any] = cfg
        self.policy_version: str = cfg["policy_version"]

        hc = cfg["hardware_constraints"]
        self.fan_min_pct = float(hc["fan_min_pct"])
        self.fc_hall_max = float(hc["fc_hall_max"])
        self.pu_lo = np.array([self.fan_min_pct] * 6 + [0.0] * 6 + [0.0] * 4 + [float(hc.get("chw_sup_min_c", 15.0)), float(hc.get("chw_flow_min_raw", 2000.0))], dtype=np.float64)
        self.pu_hi = np.array([float(hc.get("fan_max_pct", 100.0))] * 6 + [float(hc.get("comp_max_pct", 100.0))] * 6 + [1.0] * 4 + [float(hc.get("chw_sup_max_c", 22.0)), float(hc.get("chw_flow_max_raw", 7000.0))], dtype=np.float64)

        paths = get_paths()
        phys_cfg, phys_controllers, phys_shield, phys_sim = _import_physics_modules(paths["physics_sim_dir"])

        HardLimits = phys_cfg.HardLimits
        PolicyMLP = phys_controllers.PolicyMLP
        build_rich_obs = phys_controllers.build_rich_obs
        SafetyShield = phys_shield.SafetyShield
        check_step_violations = phys_shield.check_step_violations
        DataCenterPhysicsSimulator = phys_sim.DataCenterPhysicsSimulator
        SimState = phys_sim.SimState

        self._build_rich_obs = build_rich_obs
        self._check_viols = check_step_violations
        self._SimState = SimState

        self.limits = HardLimits(
            fan_min_pct=self.fan_min_pct,
            fan_max_pct=float(hc.get("fan_max_pct", 100.0)),
            comp_min_pct=float(hc.get("comp_min_pct", 0.0)),
            comp_max_pct=float(hc.get("comp_max_pct", 100.0)),
            fc_min=0.0,
            fc_max=self.fc_hall_max,
            chw_sup_min_c=float(hc.get("chw_sup_min_c", 15.0)),
            chw_sup_max_c=float(hc.get("chw_sup_max_c", 22.0)),
            chw_flow_min_raw=float(hc.get("chw_flow_min_raw", 2000.0)),
            chw_flow_max_raw=float(hc.get("chw_flow_max_raw", 7000.0)),
            fc_max_outdoor_c=float(hc.get("fc_max_outdoor_c", 18.0)),
            fc_min_approach_c=float(hc.get("fc_min_approach_c", 1.0)),
            rack_max_hard_c=float(hc.get("rack_max_hard_c", 32.0)),
            rack_avg_max_c=float(hc.get("rack_avg_max_c", 29.0)),
            gpu_max_hard_c=float(hc.get("gpu_max_hard_c", 85.0)),
            max_delta_fan_pct=float(hc.get("max_delta_fan_pct", 6.0)),
            max_delta_comp_pct=float(hc.get("max_delta_comp_pct", 10.0)),
            max_delta_fc=float(hc.get("max_delta_fc", 0.25)),
            max_delta_chw_sup_c=float(hc.get("max_delta_chw_sup_c", 0.50)),
            max_delta_chw_flow=float(hc.get("max_delta_chw_flow", 400.0)),
        )
        self.sim = DataCenterPhysicsSimulator.load(paths["physics_params_v2"])
        self.shield = SafetyShield(
            self.sim,
            limits=self.limits,
            temp_margin_c=float(hc.get("temp_margin_c", 0.25)),
            lookahead_steps=int(hc.get("lookahead_steps", 3)),
        )

        # Load and strictly validate both checkpoints (22 -> 16 CRAC, 22 -> 2 Chiller)
        self.crac_ckpt_path = profile_dir / cfg["crac_checkpoint"]
        self.chiller_ckpt_path = profile_dir / cfg["chiller_checkpoint"]

        d_c = np.load(self.crac_ckpt_path)
        assert d_c["W1"].shape[0] == 22 and d_c["W3"].shape[1] == 16, (
            f"Unexpected CRAC checkpoint shape: in={d_c['W1'].shape[0]}, out={d_c['W3'].shape[1]}"
        )
        self.crac_policy = PolicyMLP(d_c["W1"].shape[0], d_c["W1"].shape[1], d_c["W3"].shape[1], seed=0)
        self.crac_policy.load(self.crac_ckpt_path)

        d_h = np.load(self.chiller_ckpt_path)
        assert d_h["W1"].shape[0] == 22 and d_h["W3"].shape[1] == 2, (
            f"Unexpected Chiller checkpoint shape: in={d_h['W1'].shape[0]}, out={d_h['W3'].shape[1]}"
        )
        self.chiller_policy = PolicyMLP(d_h["W1"].shape[0], d_h["W1"].shape[1], d_h["W3"].shape[1], seed=0)
        self.chiller_policy.load(self.chiller_ckpt_path)

        self.opt_state = None
        self.base_state = None
        self.prev_opt_ctrl = None

    @staticmethod
    def _pu_to_hall(u18: np.ndarray) -> np.ndarray:
        return np.array([
            float(np.mean(u18[0:6])),
            float(np.mean(u18[6:12])),
            float(np.sum(u18[12:16]) / 6.0),  # cdz5 & cdz6 always 0.0 (max = 4/6 = 0.667)!
            float(u18[16]),
            float(u18[17]),
        ], dtype=np.float64)

    @staticmethod
    def _format_u18(u18: np.ndarray) -> dict[str, Any]:
        return {
            "crac_units": {
                uid: {
                    "fan_speed_pct": round(float(u18[i]), 2),
                    "compressor_pct": round(float(u18[6 + i]), 2),
                    "free_cooling_status": round(float(u18[12 + i]), 3) if i < 4 else 0.0,
                }
                for i, uid in enumerate(CRAC_IDS)
            },
            "chiller_chw": {
                "chw_supply_temp_c": round(float(u18[16]), 2),
                "chw_flow_raw": round(float(u18[17]), 1),
            },
        }

    def reset_states(self, init_row: dict[str, Any]) -> None:
        """Initialize both baseline & optimized simulator states ONCE from identical initial readings."""
        s = self._SimState(
            t_rack_avg_c=np.asarray(init_row["rack_avg_c"], dtype=np.float64),
            t_rack_max_c=np.asarray(init_row["rack_max_c"], dtype=np.float64),
            t_rack_gpu_c=np.asarray(init_row["rack_gpu_c"], dtype=np.float64),
            t_sup_c=float(init_row["t_sup_c"]),
            t_ret_c=float(init_row["t_ret_c"]),
            t_chw_ret_c=float(init_row["t_chw_ret_c"]),
        )
        self.opt_state = s.copy()
        self.base_state = s.copy()
        lo, hi = self.limits.action_lo(), self.limits.action_hi()
        p = np.clip(np.asarray(init_row["hist_ctrl_5"], dtype=np.float64), lo, hi)
        if init_row["t_out_c"] > self.limits.fc_max_outdoor_c or init_row["t_out_c"] > p[3] - self.limits.fc_min_approach_c:
            p[2] = 0.0
        self.prev_opt_ctrl = p

    def step(
        self,
        tick_ctx: dict[str, Any],
        scenario_id: str,
        dt_hours: float | None = None,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Run ONE closed-loop step returning DB row for `rl_decisions` + energy info."""
        step_h = float(dt_hours) if (dt_hours is not None and dt_hours > 0) else STEP_HOURS
        assert self.opt_state is not None and self.base_state is not None and self.prev_opt_ctrl is not None
        p_rack = np.asarray(tick_ctx["rack_power_kw"], dtype=np.float64)
        p_it = float(tick_ctx["p_it_kw"])
        t_out = float(tick_ctx["t_out_c"])
        rh = float(tick_ctx["rh_pct"])
        tod_s = float(tick_ctx["tod_sin"])
        tod_c = float(tick_ctx["tod_cos"])
        hist_ctrl = np.asarray(tick_ctx["hist_ctrl_5"], dtype=np.float64)

        obs = self._build_rich_obs(self.opt_state, self.prev_opt_ctrl, p_it, p_rack, t_out, rh, tod_s, tod_c, 1.0)

        # Separate independent inference: CRAC (16 actions) + Chiller (2 actions)
        a_crac = np.clip(self.crac_policy.forward(obs), -1.0, 1.0)
        a_chw = np.clip(self.chiller_policy.forward(obs), -1.0, 1.0)
        u16_req = self.pu_lo[:16] + 0.5 * (a_crac + 1.0) * (self.pu_hi[:16] - self.pu_lo[:16])
        u2_req = self.pu_lo[16:18] + 0.5 * (a_chw + 1.0) * (self.pu_hi[16:18] - self.pu_lo[16:18])
        u18_req = np.concatenate([u16_req, u2_req])
        hall_req = self._pu_to_hall(u18_req)

        # Safety shield validates & clamps hall-equivalent command under active profile limits
        dec = self.shield.filter(hall_req, self.prev_opt_ctrl, self.opt_state, p_rack, p_it, t_out, 1.0)
        hall_exec = dec.safe_action

        # Map executed safe adjustment cleanly back onto 18 per-unit/CHW actions (fc_5..6 ALWAYS 0!)
        u18_exec = u18_req.copy()
        u18_exec[0:6] = np.clip(u18_exec[0:6] + (hall_exec[0] - float(np.mean(u18_exec[0:6]))), self.fan_min_pct, 100.0)
        u18_exec[6:12] = np.clip(u18_exec[6:12] + (hall_exec[1] - float(np.mean(u18_exec[6:12]))), 0.0, 100.0)
        if t_out > self.limits.fc_max_outdoor_c or t_out > hall_exec[3] - self.limits.fc_min_approach_c:
            u18_exec[12:16] = 0.0
        elif float(np.sum(u18_exec[12:16]) / 6.0) > 1e-6:
            scale = hall_exec[2] / float(np.sum(u18_exec[12:16]) / 6.0)
            u18_exec[12:16] = np.clip(u18_exec[12:16] * scale, 0.0, 1.0)
        u18_exec[16:18] = hall_exec[3:5]

        # Advance BOTH baseline (historical actions) and optimized (Split RL 16+2) on IDENTICAL physics!
        base_out = self.sim.step(self.base_state, p_rack, p_it, hist_ctrl, t_out, 1.0)
        opt_out = self.sim.step(self.opt_state, p_rack, p_it, hall_exec, t_out, 1.0)

        viols = self._check_viols(opt_out.state, hall_exec, self.prev_opt_ctrl, t_out, self.limits)
        n_therm = sum(1 for v in viols if v["constraint"] in ("rack_max_temp", "rack_avg_temp", "gpu_max_temp", "supply_air_high", "supply_air_low"))

        b_kwh = float(base_out.p_cool_total_kw) * step_h
        o_kwh = float(opt_out.p_cool_total_kw) * step_h
        s_kwh = b_kwh - o_kwh
        step_pct = (100.0 * s_kwh / b_kwh) if b_kwh > 0 else 0.0

        req_fmt = self._format_u18(u18_req)
        exec_fmt = self._format_u18(u18_exec)
        state_summary = {
            "t_rack_max_worst_c": round(float(self.opt_state.t_rack_max_c.max()), 3),
            "t_rack_avg_mean_c": round(float(self.opt_state.t_rack_avg_c.mean()), 3),
            "t_sup_c": round(float(self.opt_state.t_sup_c), 3),
            "t_ret_c": round(float(self.opt_state.t_ret_c), 3),
            "t_out_c": round(t_out, 3),
            "p_it_kw": round(p_it, 2),
        }
        pred_racks = {
            f"rack_{rid}": {
                "avg_c": round(float(opt_out.state.t_rack_avg_c[i]), 3),
                "max_c": round(float(opt_out.state.t_rack_max_c[i]), 3),
                "gpu_max_c": round(float(opt_out.state.t_rack_gpu_c[i]), 3),
            }
            for i, rid in enumerate(RACK_IDS)
        }

        row = (
            scenario_id,
            tick_ctx["ts"],
            json.dumps(state_summary),
            json.dumps(req_fmt),
            json.dumps(exec_fmt),
            json.dumps(exec_fmt["crac_units"]),
            json.dumps(exec_fmt["chiller_chw"]),
            bool(dec.intervened),
            "|".join(dec.reasons),
            round(float(opt_out.state.t_rack_avg_c.mean()), 3),
            round(float(opt_out.state.t_rack_max_c.max()), 3),
            round(float(opt_out.state.t_sup_c), 3),
            round(float(opt_out.state.t_chw_ret_c), 3),
            json.dumps(pred_racks),
            int(n_therm),
            int(len(viols)),
            round(float(base_out.p_cool_total_kw), 3),
            round(float(opt_out.p_cool_total_kw), 3),
            round(b_kwh, 4),
            round(o_kwh, 4),
            round(s_kwh, 4),
            round(step_pct, 3),
            round(float(opt_out.p_fan_kw), 3),
            round(float(opt_out.p_comp_kw), 3),
            round(float(opt_out.p_cdz_kw), 3),
            round(float(opt_out.p_chiller_kw), 3),
            round(float(opt_out.p_pump_kw), 3),
            round(float(opt_out.p_other_kw), 3),
            round(p_it, 3),
            self.policy_version,
        )

        self.base_state = base_out.state
        self.opt_state = opt_out.state
        self.prev_opt_ctrl = hall_exec

        return row, {
            "baseline_p_cool_kw": float(base_out.p_cool_total_kw),
            "optimized_p_cool_kw": float(opt_out.p_cool_total_kw),
            "it_kw": p_it,
            "components_kw": {
                "fan": float(opt_out.p_fan_kw),
                "comp": float(opt_out.p_comp_kw),
                "crac_base": float(opt_out.p_cdz_kw - opt_out.p_fan_kw - opt_out.p_comp_kw),
                "chiller": float(opt_out.p_chiller_kw),
                "pump": float(opt_out.p_pump_kw),
                "other": float(opt_out.p_other_kw),
            },
            "exec_u18": u18_exec,
            "shield_intervened": bool(dec.intervened),
            "thermal_violations": int(n_therm),
            "total_violations": int(len(viols)),
            "policy_version": self.policy_version,
        }
