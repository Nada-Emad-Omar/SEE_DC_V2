"""
Fair Controller Suite for Closed-Loop Benchmarking:

  1. HistoricalOperatorController : Replays recorded Marconi100 operator actions
  2. ConstantSafeController       : Fixed conservative operating point
  3. PIDController                : Industrial dual-loop feedback PID with anti-windup
  4. RuleBasedController          : ASHRAE-aware weather + load + hotspot feedback rules
  5. LegacyESRLController         : Standard compact MLP trained with ES-RL (baseline v1)
  6. ImprovedRLController         : Enhanced Residual-MLP + rich thermal/weather state
                                    (trained with multi-seed ES-RL and compared vs TD3!)
  7. CEMMPCController             : Receding-horizon Cross-Entropy Method MPC
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from config import HARD_LIMITS, HardLimits
from simulator import DataCenterPhysicsSimulator, SimState


def build_rich_obs(
    state: SimState,
    prev_ctrl: np.ndarray,
    p_it_kw: float,
    p_rack_kw: np.ndarray,
    t_out_c: float,
    rh_pct: float,
    tod_sin: float,
    tod_cos: float,
    crac_cap_factor: float = 1.0,
) -> np.ndarray:
    """
    22-dimensional physics-informed state representation for Improved RL:
      - Per-rack average temps (6) + worst hotspot T_max (1) + worst GPU temp (1)
      - Thermal headroom to hard ceiling (1) + air temperatures (T_sup, T_ret, T_chw_ret) (3)
      - Disturbances: P_IT, P_slice, T_out, RH, time-of-day (sin, cos), free-cool margin (7)
      - Equipment capacity factor (fault awareness!) (1)
      - Previous fan & CHW setpoint (slew-rate awareness!) (2)
    """
    t_max_worst = float(np.max(state.t_rack_max_c))
    t_gpu_worst = float(np.max(state.t_rack_gpu_c))
    fc_margin = max(-10.0, min(15.0, HARD_LIMITS.fc_max_outdoor_c - t_out_c))

    obs = np.zeros(22, dtype=np.float32)
    obs[0:6] = (state.t_rack_avg_c - 24.0) / 4.0
    obs[6] = (t_max_worst - 28.5) / 2.5
    obs[7] = (t_gpu_worst - 55.0) / 15.0
    obs[8] = (HARD_LIMITS.rack_max_hard_c - t_max_worst) / 3.0  # thermal headroom!
    obs[9] = (state.t_sup_c - 20.0) / 4.0
    obs[10] = (state.t_ret_c - 25.0) / 3.0
    obs[11] = (state.t_chw_ret_c - 22.0) / 4.0
    obs[12] = (p_it_kw - 820.0) / 100.0
    obs[13] = (float(np.sum(p_rack_kw)) - 100.0) / 15.0
    obs[14] = (t_out_c - 15.0) / 12.0
    obs[15] = (rh_pct - 50.0) / 25.0
    obs[16] = float(tod_sin)
    obs[17] = float(tod_cos)
    obs[18] = fc_margin / 10.0
    obs[19] = (crac_cap_factor - 1.0) * 5.0
    obs[20] = (float(prev_ctrl[0]) - 60.0) / 25.0
    obs[21] = (float(prev_ctrl[3]) - 18.0) / 4.0
    return obs


def apply_equipment_scope(
    proposed_ctrl: np.ndarray,
    baseline_ctrl: np.ndarray,
    crac_frac: float,
    controls_chw: bool,
) -> np.ndarray:
    """
    Map a policy's proposed control vector onto a real Marconi100 equipment scope:
      - crac_4_fc (4/6 CRACs): blends 2/3 proposed air-side + 1/3 baseline PID; CHW = baseline
      - crac_6_all (6/6 CRACs): uses full proposed air-side; CHW = baseline
      - all_plant (6 CRACs + Chiller): uses full proposed vector
    Zero invented equipment! Every scope corresponds directly to real telemetry.
    """
    out = baseline_ctrl.copy()
    out[0:3] = crac_frac * proposed_ctrl[0:3] + (1.0 - crac_frac) * baseline_ctrl[0:3]
    if controls_chw:
        out[3:5] = proposed_ctrl[3:5]
    return out


# ---------------------------------------------------------------------------
# 1. Constant-Safe Baseline
# ---------------------------------------------------------------------------
class ConstantSafeController:
    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.ctrl = np.clip(np.array([62.0, 12.0, 0.0, 16.0, 4800.0]), lo, hi)

    def reset(self) -> None:
        pass

    def act(self, state: SimState, prev_ctrl: np.ndarray, t_out_c: float, **kwargs) -> np.ndarray:
        c = self.ctrl.copy()
        c[2] = 0.25 if (t_out_c <= HARD_LIMITS.fc_max_outdoor_c and t_out_c <= c[3] - 1.0) else 0.0
        return c


# ---------------------------------------------------------------------------
# 2. Conventional Industrial Dual-Loop PID Controller (with Anti-Windup)
# ---------------------------------------------------------------------------
class PIDController:
    """
    Realistic commercial data-center PID controller:
      - Loop 1 (air-side): regulates worst rack hotspot `T_max` toward setpoint
        (default 28.0 C, matching typical conservative ops!) by staging fan speed,
        DX compressor utilization, and CHW flow in sequence.
      - Loop 2 (chilled-water): fixed conservative 16.0 C CHW supply setpoint
        (matching Marconi100's actual locked 16.0 C PID setpoint!).
      - Free cooling enabled modestly only when outdoor temp < 15 C.
    """

    def __init__(self, lo: np.ndarray, hi: np.ndarray, setpoint_c: float = 28.0):
        self.lo = lo
        self.hi = hi
        self.setpoint_c = float(setpoint_c)
        self.integral = 0.0
        self.prev_err = 0.0

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_err = 0.0

    def act(self, state: SimState, prev_ctrl: np.ndarray, t_out_c: float, **kwargs) -> np.ndarray:
        t_max = float(np.max(state.t_rack_max_c))
        err = t_max - self.setpoint_c  # > 0 means too hot -> add cooling
        self.integral = float(np.clip(self.integral + err, -6.0, 12.0))
        deriv = err - self.prev_err
        self.prev_err = err

        # Combined cooling demand signal u in [0, 1]
        u = float(np.clip(0.28 + 0.32 * err + 0.06 * self.integral + 0.12 * deriv, 0.0, 1.0))

        # Standard commercial staging: moderate base fan (60%), DX trim, fixed CHW 16 C
        fan = float(np.clip(60.0 + 35.0 * max(0.0, u - 0.35), self.lo[0], self.hi[0]))
        comp = float(np.clip(100.0 * max(0.0, (u - 0.12) / 0.88), self.lo[1], self.hi[1]))
        fc = 0.35 if (t_out_c <= 15.0) else 0.0
        chw_sup = float(np.clip(16.0, self.lo[3], self.hi[3]))
        chw_flow = float(np.clip(4200.0 + 2200.0 * u, self.lo[4], self.hi[4]))
        return np.array([fan, comp, fc, chw_sup, chw_flow], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Rule-Based Engineering Controller (ASHRAE Weather Reset + Free Cooling)
# ---------------------------------------------------------------------------
class RuleBasedController:
    """Weather-compensated CHW supply reset + aggressive free cooling + staged trim."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, target_c: float = 29.0):
        self.lo = lo
        self.hi = hi
        self.target_c = float(target_c)

    def reset(self) -> None:
        pass

    def act(self, state: SimState, prev_ctrl: np.ndarray, t_out_c: float, **kwargs) -> np.ndarray:
        t_max = float(np.max(state.t_rack_max_c))
        margin = self.target_c - t_max  # >0 means safe headroom

        # Aggressive free cooling whenever thermodynamically allowed
        fc_lim = min(HARD_LIMITS.fc_max_outdoor_c, 22.0)
        chw_target = float(np.clip(16.0 + 2.2 * np.clip(margin - 0.3, 0.0, 2.5), self.lo[3], self.hi[3]))
        fc = 1.0 if (t_out_c <= fc_lim and t_out_c <= chw_target - 1.5) else 0.0

        # Keep fan near minimum safe speed (cubic law!) unless close to limit
        fan = float(np.clip(self.lo[0] + max(0.0, 1.0 - margin) * 18.0, self.lo[0], self.hi[0]))
        comp = float(np.clip(max(0.0, 0.8 - margin) * 40.0, self.lo[1], self.hi[1]))
        chw_flow = float(np.clip(4200.0 + max(0.0, 1.2 - margin) * 1400.0, self.lo[4], self.hi[4]))
        return np.array([fan, comp, fc, chw_target, chw_flow], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Compact NumPy Neural Policy (shared by Legacy ES-RL & Improved RL)
# ---------------------------------------------------------------------------
class PolicyMLP:
    """2-hidden-layer tanh MLP with optional skip-bias initialization."""

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / in_dim), (in_dim, hid_dim))
        self.b1 = np.zeros(hid_dim)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hid_dim), (hid_dim, hid_dim))
        self.b2 = np.zeros(hid_dim)
        self.W3 = rng.normal(0.0, 0.04, (hid_dim, out_dim))
        self.b3 = np.zeros(out_dim)

    def params(self) -> list[np.ndarray]:
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def get_flat(self) -> np.ndarray:
        return np.concatenate([p.ravel() for p in self.params()])

    def set_flat(self, theta: np.ndarray) -> None:
        off = 0
        for p in self.params():
            n = p.size
            p[:] = theta[off:off + n].reshape(p.shape)
            off += n

    def forward(self, obs: np.ndarray) -> np.ndarray:
        h1 = np.tanh(obs @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return np.tanh(h2 @ self.W3 + self.b3)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3)

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.W1[:], self.b1[:] = d["W1"], d["b1"]
        self.W2[:], self.b2[:] = d["W2"], d["b2"]
        self.W3[:], self.b3[:] = d["W3"], d["b3"]


class NeuralRLController:
    """Wrapper mapping PolicyMLP normalized output [-1, 1] -> physical actions."""

    def __init__(self, policy: PolicyMLP, lo: np.ndarray, hi: np.ndarray):
        self.policy = policy
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)

    def reset(self) -> None:
        pass

    def act_from_obs(self, obs: np.ndarray) -> np.ndarray:
        a = np.clip(self.policy.forward(obs), -1.0, 1.0)
        return self.lo + 0.5 * (a + 1.0) * (self.hi - self.lo)

    def act(
        self,
        state: SimState,
        prev_ctrl: np.ndarray,
        t_out_c: float,
        p_it_kw: float,
        p_rack_kw: np.ndarray,
        rh_pct: float,
        tod_sin: float,
        tod_cos: float,
        crac_cap_factor: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        obs = build_rich_obs(state, prev_ctrl, p_it_kw, p_rack_kw, t_out_c, rh_pct, tod_sin, tod_cos, crac_cap_factor)
        return self.act_from_obs(obs)


# ---------------------------------------------------------------------------
# 5. CEM-MPC Receding-Horizon Baseline
# ---------------------------------------------------------------------------
class CEMMPCController:
    """Planning baseline optimizing smooth constant actions over horizon H."""

    def __init__(
        self,
        sim: DataCenterPhysicsSimulator,
        lo: np.ndarray,
        hi: np.ndarray,
        target_c: float = 29.0,
        horizon: int = 4,
        n_samples: int = 24,
        n_elites: int = 6,
        n_iters: int = 2,
        seed: int = 7,
    ):
        self.sim = sim
        self.lo = lo
        self.hi = hi
        self.target_c = float(target_c)
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.rng = np.random.default_rng(seed)
        self.last_ctrl = None
        self.step_count = 0

    def reset(self) -> None:
        self.last_ctrl = None
        self.step_count = 0

    def act(
        self,
        state: SimState,
        prev_ctrl: np.ndarray,
        t_out_c: float,
        p_it_kw: float,
        p_rack_kw: np.ndarray,
        crac_cap_factor: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        self.step_count += 1
        # Re-plan every 2 steps (10 min) for clean compute budget
        if self.last_ctrl is not None and (self.step_count % 2 == 0):
            return self.last_ctrl.copy()

        span = np.maximum(self.hi - self.lo, 1e-6)
        md = HARD_LIMITS.max_deltas()
        mu = prev_ctrl.copy()
        std = np.minimum(0.45 * span, 2.0 * md)

        for _ in range(self.n_iters):
            cands = np.clip(self.rng.normal(mu, std, size=(self.n_samples, 5)), self.lo, self.hi)
            # Enforce weather gate on candidate free cooling
            if t_out_c > HARD_LIMITS.fc_max_outdoor_c:
                cands[:, 2] = 0.0
            cands[0] = prev_ctrl
            # Also include aggressive-efficiency seed candidate
            cands[1] = np.clip(np.array([
                self.lo[0], 0.0,
                1.0 if t_out_c <= HARD_LIMITS.fc_max_outdoor_c else 0.0,
                min(self.hi[3], prev_ctrl[3] + md[3]),
                min(self.hi[4], max(self.lo[4], prev_ctrl[4] + 100.0)),
            ]), self.lo, self.hi)

            costs = np.empty(self.n_samples, dtype=np.float64)
            for m in range(self.n_samples):
                # Enforce single-step slew from prev_ctrl for fair planning
                ctrl = prev_ctrl + np.clip(cands[m] - prev_ctrl, -md, md)
                ctrl = np.clip(ctrl, self.lo, self.hi)
                if t_out_c > HARD_LIMITS.fc_max_outdoor_c or t_out_c > ctrl[3] - 1.0:
                    ctrl[2] = 0.0
                st = state.copy()
                cost = 0.0
                for _ in range(self.horizon):
                    out = self.sim.step(st, p_rack_kw, p_it_kw, ctrl, t_out_c, crac_cap_factor)
                    st = out.state
                    tmax = float(np.max(st.t_rack_max_c))
                    tavg = float(np.max(st.t_rack_avg_c))
                    cost += out.p_cool_total_kw / 300.0
                    if tmax > self.target_c:
                        cost += 6.0 * (tmax - self.target_c) ** 2
                    if tmax > HARD_LIMITS.rack_max_hard_c:
                        cost += 50.0 * (tmax - HARD_LIMITS.rack_max_hard_c + 0.2) ** 2
                    if tavg > HARD_LIMITS.rack_avg_max_c:
                        cost += 20.0 * (tavg - HARD_LIMITS.rack_avg_max_c) ** 2
                costs[m] = cost
                cands[m] = ctrl

            elites = np.argsort(costs)[:self.n_elites]
            mu = cands[elites].mean(axis=0)
            std = np.maximum(cands[elites].std(axis=0), 0.05 * md)

        self.last_ctrl = np.clip(mu, self.lo, self.hi)
        return self.last_ctrl.copy()
