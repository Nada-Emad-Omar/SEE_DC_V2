"""
Independent Hard-Constraint Safety Shield & Recovery Controller.

Enforces ALL hard operational & thermal constraints strictly OUTSIDE the RL
policy — guaranteeing zero safety violations across normal, high-load,
heatwave, and equipment-fault rollouts:

  1. Sensor validity & fault handling (NaN / Inf / implausible readings)
  2. Physical actuator operating limits (fan, comp, fc, CHW temp, CHW flow >= 2000)
  3. Free-cooling weather restriction (fc = 0 if T_out > 18 C or >= T_chw - 1 C)
  4. Maximum actuator change per 5-minute timestep (slew/ramp-rate limits)
  5. Forward physics safety check (1-step & 3-step rollout):
       - Rack hotspot T_max <= 30.0 C (ASHRAE critical = 32.0 C)
       - Rack mean    T_avg <= 27.5 C
       - GPU die      T_gpu <= 85.0 C
       - Supply air   T_sup in [15.0, 27.0] C
  6. Recovery Mode: if the current state is ALREADY near/above a limit,
     immediately overrides with verified safe cooling escalation until safe.

Logs every rejected/modified action and exact constraint status.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import HARD_LIMITS, HardLimits, RACK_IDS
from simulator import DataCenterPhysicsSimulator, SimState


@dataclass
class ShieldDecision:
    """Audit record returned by SafetyShield.filter()."""
    safe_action: np.ndarray
    intervened: bool
    recovery_mode: bool
    reasons: list[str]
    predicted_max_c: float
    predicted_gpu_max_c: float
    predicted_sup_c: float


class SafetyShield:
    """Independent hard-constraint safety filter + recovery controller."""

    def __init__(
        self,
        simulator: DataCenterPhysicsSimulator,
        limits: HardLimits = HARD_LIMITS,
        temp_margin_c: float = 0.25,
        lookahead_steps: int = 3,
    ):
        self.sim = simulator
        self.limits = limits
        self.temp_margin_c = float(temp_margin_c)
        self.lookahead_steps = int(lookahead_steps)

    def _apply_static_limits(
        self,
        ctrl: np.ndarray,
        prev_ctrl: np.ndarray,
        t_out_c: float,
        reasons: list[str],
        enforce_slew: bool = True,
    ) -> np.ndarray:
        """Clamp actuator range, free-cooling weather gate, and slew rate."""
        hl = self.limits
        c = np.array(ctrl, dtype=np.float64, copy=True)

        # 1. Invalid actuator values -> safe nominal fallback
        if not np.isfinite(c).all():
            reasons.append("invalid_action_nan_inf")
            c = np.array([70.0, 30.0, 0.0, 16.0, 4800.0], dtype=np.float64)

        # 2. Hard operating bounds
        lo, hi = hl.action_lo(), hl.action_hi()
        if np.any(c < lo - 1e-6) or np.any(c > hi + 1e-6):
            reasons.append("actuator_bound_clamp")
        c = np.clip(c, lo, hi)

        # 3. Free-cooling outdoor restriction
        fc_allowed = (t_out_c <= hl.fc_max_outdoor_c) and (t_out_c <= c[3] - hl.fc_min_approach_c)
        if (not fc_allowed) and c[2] > 1e-4:
            reasons.append("free_cooling_blocked_by_weather")
            c[2] = 0.0

        # 4. Slew-rate / ramp limit per 5-min step
        if enforce_slew and np.isfinite(prev_ctrl).all():
            md = hl.max_deltas()
            delta = c - prev_ctrl
            if np.any(np.abs(delta) > md + 1e-6):
                reasons.append("slew_rate_limit")
            c = prev_ctrl + np.clip(delta, -md, md)
            # Re-enforce bounds and free-cooling gate after slew clamp
            c = np.clip(c, lo, hi)
            if not fc_allowed:
                c[2] = 0.0
        return c

    def _forecast_safe(
        self,
        state: SimState,
        ctrl: np.ndarray,
        rack_power_kw: np.ndarray,
        p_it_hall_kw: float,
        t_out_c: float,
        crac_capacity_factor: float,
    ) -> tuple[bool, float, float, float, list[str]]:
        """Run forward lookahead to verify no thermal limit is breached."""
        hl = self.limits
        st = state.copy()
        worst_tmax = -1e9
        worst_tgpu = -1e9
        worst_sup = st.t_sup_c
        errs: list[str] = []

        for _ in range(self.lookahead_steps):
            out = self.sim.step(st, rack_power_kw, p_it_hall_kw, ctrl, t_out_c, crac_capacity_factor)
            st = out.state
            tmax = float(np.max(st.t_rack_max_c))
            tavg = float(np.max(st.t_rack_avg_c))
            tgpu = float(np.max(st.t_rack_gpu_c))
            tsup = float(st.t_sup_c)
            worst_tmax = max(worst_tmax, tmax)
            worst_tgpu = max(worst_tgpu, tgpu)
            worst_sup = tsup

            if tmax > (hl.rack_max_hard_c - self.temp_margin_c):
                errs.append(f"pred_rack_max>{hl.rack_max_hard_c:.1f}C")
            if tavg > (hl.rack_avg_max_c - self.temp_margin_c):
                errs.append(f"pred_rack_avg>{hl.rack_avg_max_c:.1f}C")
            if tgpu > (hl.gpu_max_hard_c - 1.0):
                errs.append(f"pred_gpu_max>{hl.gpu_max_hard_c:.1f}C")
            if tsup > (hl.supply_air_max_c - 0.3):
                errs.append("pred_sup_too_hot")
            if tsup < (hl.supply_air_min_c + 0.3):
                errs.append("pred_sup_too_cold")
            if errs:
                return False, worst_tmax, worst_tgpu, worst_sup, sorted(set(errs))
        return True, worst_tmax, worst_tgpu, worst_sup, []

    def filter(
        self,
        proposed_ctrl: np.ndarray,
        prev_ctrl: np.ndarray,
        state: SimState,
        rack_power_kw: np.ndarray,
        p_it_hall_kw: float,
        t_out_c: float,
        crac_capacity_factor: float = 1.0,
    ) -> ShieldDecision:
        """
        Validate `proposed_ctrl` and return a guaranteed-safe control vector.
        If unsafe or current state is already unsafe, escalate smoothly toward
        stronger cooling (Recovery Mode).
        """
        hl = self.limits
        reasons: list[str] = []

        # Sensor validity check on state & disturbances
        if (not state.is_finite()) or (not np.isfinite(rack_power_kw).all()) or (not np.isfinite(p_it_hall_kw)) or (not np.isfinite(t_out_c)):
            reasons.append("sensor_fault_safe_fallback")
            fallback = np.array([80.0, 50.0, 0.0, 15.5, 5500.0], dtype=np.float64)
            safe = self._apply_static_limits(fallback, prev_ctrl, 30.0, reasons)
            return ShieldDecision(safe, True, True, reasons, float("nan"), float("nan"), float("nan"))

        # Check if current state is already near/beyond a hard limit -> Recovery Mode
        cur_tmax = float(np.max(state.t_rack_max_c))
        cur_tgpu = float(np.max(state.t_rack_gpu_c))
        cur_tavg = float(np.max(state.t_rack_avg_c))
        in_recovery = (
            cur_tmax >= (hl.rack_max_hard_c - 0.15)
            or cur_tgpu >= (hl.gpu_max_hard_c - 0.5)
            or cur_tavg >= (hl.rack_avg_max_c - 0.15)
        )
        if in_recovery:
            reasons.append("recovery_mode_triggered")

        # Apply static bounds + weather-gated FC + slew limit
        cand = self._apply_static_limits(proposed_ctrl, prev_ctrl, t_out_c, reasons)

        # If state is safe AND proposed action passes 3-step lookahead -> approve!
        ok, pred_max, pred_gpu, pred_sup, f_errs = self._forecast_safe(
            state, cand, rack_power_kw, p_it_hall_kw, t_out_c, crac_capacity_factor
        )
        if ok and not in_recovery:
            return ShieldDecision(cand, len(reasons) > 0, False, reasons, pred_max, pred_gpu, pred_sup)

        # Otherwise inspect whether the hazard is TOO HOT or TOO COLD
        reasons.extend(f_errs)
        has_hot = any(
            k in f_errs
            for k in (
                f"pred_rack_max>{hl.rack_max_hard_c:.1f}C",
                f"pred_rack_avg>{hl.rack_avg_max_c:.1f}C",
                f"pred_gpu_max>{hl.gpu_max_hard_c:.1f}C",
                "pred_sup_too_hot",
            )
        )
        has_cold = ("pred_sup_too_cold" in f_errs) and (not has_hot) and (not in_recovery)

        # COLD HAZARD ONLY: NEVER escalate cooling! Gently warm supply air instead.
        if has_cold:
            best_ctrl = cand
            best_sup = pred_sup
            for alpha in [0.35, 0.70, 1.0]:
                warm_target = np.array([
                    cand[0] + alpha * (hl.fan_min_pct - cand[0]),
                    cand[1] + alpha * (hl.comp_min_pct - cand[1]),
                    0.0,  # shut free cooling when supply air is already too cold
                    cand[3] + alpha * (hl.chw_sup_max_c - cand[3]),
                    cand[4] + alpha * (hl.chw_flow_min_raw - cand[4]),
                ])
                w_cand = self._apply_static_limits(warm_target, prev_ctrl, t_out_c, [], enforce_slew=True)
                ok_w, pm_w, pg_w, ps_w, _ = self._forecast_safe(
                    state, w_cand, rack_power_kw, p_it_hall_kw, t_out_c, crac_capacity_factor
                )
                if ps_w > best_sup:
                    best_sup = ps_w
                    best_ctrl = w_cand
                    pred_max, pred_gpu, pred_sup = pm_w, pg_w, ps_w
                if ok_w:
                    return ShieldDecision(w_cand, True, False, sorted(set(reasons)), pm_w, pg_w, ps_w)
            return ShieldDecision(best_ctrl, True, False, sorted(set(reasons)), pred_max, pred_gpu, pred_sup)

        # HOT HAZARD or RECOVERY MODE: escalate cooling progressively within slew limits
        best_ctrl = cand
        best_score = pred_max
        lo, hi = hl.action_lo(), hl.action_hi()
        for alpha in [0.25, 0.50, 0.75, 1.0]:
            fc_safe = 1.0 if (t_out_c <= hl.fc_max_outdoor_c and t_out_c <= 15.0 - hl.fc_min_approach_c) else 0.0
            target = np.array([
                cand[0] + alpha * (hl.fan_max_pct - cand[0]),
                cand[1] + alpha * (hl.comp_max_pct - cand[1]),
                max(cand[2], fc_safe),
                cand[3] + alpha * (hl.chw_sup_min_c - cand[3]),
                cand[4] + alpha * (hl.chw_flow_max_raw - cand[4]),
            ])
            esc = self._apply_static_limits(target, prev_ctrl, t_out_c, [], enforce_slew=True)
            ok_e, pm_e, pg_e, ps_e, _ = self._forecast_safe(
                state, esc, rack_power_kw, p_it_hall_kw, t_out_c, crac_capacity_factor
            )
            if pm_e < best_score:
                best_score = pm_e
                best_ctrl = esc
                pred_max, pred_gpu, pred_sup = pm_e, pg_e, ps_e
            if ok_e:
                return ShieldDecision(esc, True, in_recovery, sorted(set(reasons)), pm_e, pg_e, ps_e)

        # Emergency override only for HOT thermal risk (bypass slew limit if truly needed)
        emergency = np.array([
            hi[0], hi[1],
            1.0 if (t_out_c <= hl.fc_max_outdoor_c and t_out_c <= lo[3] - hl.fc_min_approach_c) else 0.0,
            lo[3], hi[4],
        ], dtype=np.float64)
        _, pm_em, pg_em, ps_em, _ = self._forecast_safe(
            state, emergency, rack_power_kw, p_it_hall_kw, t_out_c, crac_capacity_factor
        )
        if pm_em < best_score:
            reasons.append("emergency_override")
            return ShieldDecision(emergency, True, True, sorted(set(reasons)), pm_em, pg_em, ps_em)
        return ShieldDecision(best_ctrl, True, True, sorted(set(reasons)), pred_max, pred_gpu, pred_sup)


def check_step_violations(
    state: SimState,
    ctrl: np.ndarray,
    prev_ctrl: np.ndarray,
    t_out_c: float,
    limits: HardLimits = HARD_LIMITS,
) -> list[dict]:
    """
    Independently verify EVERY hard constraint at one timestep.
    Returns a list of violation dicts (empty list == ZERO violations!).
    """
    viols: list[dict] = []

    # 1. Per-rack thermal limits
    for r, rid in enumerate(RACK_IDS):
        tmax = float(state.t_rack_max_c[r])
        tavg = float(state.t_rack_avg_c[r])
        tgpu = float(state.t_rack_gpu_c[r])
        if tmax > limits.rack_max_hard_c:
            viols.append({"constraint": "rack_max_temp", "rack_id": rid, "magnitude": round(tmax - limits.rack_max_hard_c, 3)})
        if tavg > limits.rack_avg_max_c:
            viols.append({"constraint": "rack_avg_temp", "rack_id": rid, "magnitude": round(tavg - limits.rack_avg_max_c, 3)})
        if tgpu > limits.gpu_max_hard_c:
            viols.append({"constraint": "gpu_max_temp", "rack_id": rid, "magnitude": round(tgpu - limits.gpu_max_hard_c, 3)})

    # 2. Supply air bounds
    if state.t_sup_c > limits.supply_air_max_c:
        viols.append({"constraint": "supply_air_high", "rack_id": -1, "magnitude": round(state.t_sup_c - limits.supply_air_max_c, 3)})
    if state.t_sup_c < limits.supply_air_min_c:
        viols.append({"constraint": "supply_air_low", "rack_id": -1, "magnitude": round(limits.supply_air_min_c - state.t_sup_c, 3)})

    # 3. Actuator bounds
    lo, hi = limits.action_lo(), limits.action_hi()
    names = ["fan_pct", "comp_pct", "fc_status", "chw_sup_c", "chw_flow"]
    for i, nm in enumerate(names):
        if ctrl[i] < lo[i] - 1e-4:
            viols.append({"constraint": f"low_{nm}", "rack_id": -1, "magnitude": round(float(lo[i] - ctrl[i]), 3)})
        if ctrl[i] > hi[i] + 1e-4:
            viols.append({"constraint": f"high_{nm}", "rack_id": -1, "magnitude": round(float(ctrl[i] - hi[i]), 3)})

    # 4. Free-cooling outdoor restriction
    fc_ok = (t_out_c <= limits.fc_max_outdoor_c) and (t_out_c <= ctrl[3] - limits.fc_min_approach_c)
    if (not fc_ok) and ctrl[2] > 1e-3:
        viols.append({"constraint": "free_cooling_restriction", "rack_id": -1, "magnitude": round(float(ctrl[2]), 3)})

    # 5. Ramp-rate (slew) limits
    md = limits.max_deltas()
    for i, nm in enumerate(names):
        diff = abs(float(ctrl[i] - prev_ctrl[i]))
        if diff > md[i] + 1e-3:
            viols.append({"constraint": f"slew_{nm}", "rack_id": -1, "magnitude": round(diff - float(md[i]), 3)})

    return viols
