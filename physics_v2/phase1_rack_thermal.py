"""
Phase 1 (v2): Server Heat Generation + Coupled Rack RC Thermal Network
            + Independent Top-of-Rack Hotspot RC ODE + GPU Die Thermal Model.

Key scientific upgrade over v1:
  In v1, `T_max = T_avg + g0` only achieved R² = 0.099 on the unseen test split
  because measured Marconi100 data shows `corr(T_max - T_avg, T_avg) = -0.87..-0.94`
  (the top-of-rack hotspot has its own thermal inertia and couples differently
  to supply air, return air, and rack power).

  In v2, EVERY rack has THREE physical thermal states:
    1. T_avg,r(t) : Rack mean intake temperature (6-rack coupled RC ODE)
    2. T_max,r(t) : Top-of-rack hotspot temperature (own coupled RC ODE!)
    3. T_gpu,r(t) : Hottest GPU die temperature in rack (thermal rise above inlet
                    driven by electrical rack power, corr = +0.81!)

  Both RC ODEs are integrated with semi-implicit Euler sub-stepping (10 x 30 s)
  so trajectories remain unconditionally stable across all control inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import least_squares

from config import (
    CONTROL_STEP_SEC,
    HEAT_DISSIPATION_RATIO,
    N_RACKS,
    SUBSTEP_DT_SEC,
    SUBSTEPS,
)
from data_loader import SplitDataset


@dataclass
class Phase1Params:
    """Calibrated parameters for Phase 1 (v2)."""
    fan_ref_pct: float
    beta_fan: float

    # Mean intake RC ODE: T_avg
    alpha_p: list[float]       # [C / (kW*s)]
    k_sup: list[float]         # [1/s]
    k_ret: list[float]         # [1/s]
    k_adj: float               # [1/s] rack-to-rack coupling
    bias_rate: list[float]     # [C/s]

    # Independent hotspot RC ODE: T_max
    m_alpha_p: list[float]     # [C / (kW*s)]
    m_k_sup: list[float]       # [1/s]
    m_k_ret: list[float]       # [1/s]
    m_k_avg: list[float]       # [1/s] vertical buoyancy coupling to T_avg
    m_bias_rate: list[float]   # [C/s]

    # GPU die temperature model: T_gpu_max
    lam_gpu: list[float]       # lag factor per 5-min step
    r_gpu_c_per_kw: list[float]# thermal resistance [C / kW rack power]
    gpu_bias_c: list[float]    # [C]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Phase1Params":
        return cls(**d)


class RackThermalModel:
    """Phase 1 physics module: heat generation, T_avg RC, T_max RC, GPU temp."""

    def __init__(self, adjacency_weights: np.ndarray, params: Phase1Params | None = None):
        self.W = np.asarray(adjacency_weights, dtype=np.float64)
        self.params = params

    @staticmethod
    def heat_generation(rack_power_kw: np.ndarray) -> np.ndarray:
        """Convert electrical server power (kW) into dissipated thermal heat (kW)."""
        return HEAT_DISSIPATION_RATIO * np.asarray(rack_power_kw, dtype=np.float64)

    def fit(self, train: SplitDataset) -> Phase1Params:
        """Calibrate T_avg RC, T_max RC, and GPU thermal model strictly on `train`."""
        mask = train.is_next_contiguous
        Q = self.heat_generation(train.rack_power_kw[:-1][mask])
        T_sup = train.t_sup_c[:-1][mask]
        T_ret = train.t_ret_c[:-1][mask]
        fan = train.controls[:-1, 0][mask]

        fan_ref = float(np.median(train.controls[:, 0]))
        beta_fan = 0.55
        fan_factor = np.clip(fan / max(fan_ref, 1.0), 0.35, 2.0) ** beta_fan

        # --- 1A. Rack average intake RC ODE ---
        T0 = train.rack_temp_avg_c[:-1][mask]
        T1 = train.rack_temp_avg_c[1:][mask]
        dT_obs = (T1 - T0) / CONTROL_STEP_SEC
        neighbor_diff = (T0 @ self.W.T) - T0 * self.W.sum(axis=1, keepdims=True).T

        x0 = np.concatenate([
            np.full(N_RACKS, 1.2e-4),
            np.full(N_RACKS, 5.0e-4),
            np.full(N_RACKS, 1.5e-4),
            np.zeros(N_RACKS),
            np.array([5.0e-5]),
        ])
        lb = np.concatenate([
            np.full(N_RACKS, 1.5e-5),
            np.full(N_RACKS, 1.0e-4),
            np.full(N_RACKS, 0.0),
            np.full(N_RACKS, -2.0e-3),
            np.array([0.0]),
        ])
        ub = np.concatenate([
            np.full(N_RACKS, 1.5e-3),
            np.full(N_RACKS, 8.0e-3),
            np.full(N_RACKS, 4.0e-3),
            np.full(N_RACKS, 2.0e-3),
            np.array([2.0e-3]),
        ])

        def resid_avg(x: np.ndarray) -> np.ndarray:
            a_p = x[0:N_RACKS]
            k_s = x[N_RACKS:2 * N_RACKS]
            k_r = x[2 * N_RACKS:3 * N_RACKS]
            b = x[3 * N_RACKS:4 * N_RACKS]
            k_a = x[4 * N_RACKS]
            pred = (
                Q * a_p
                + (T_sup[:, None] - T0) * (fan_factor[:, None] * k_s)
                + (T_ret[:, None] - T0) * k_r
                + k_a * neighbor_diff
                + b
            )
            reg = 1e-4 * np.concatenate([a_p / 1e-4, k_s / 5e-4, k_r / 2e-4, [k_a / 1e-4]])
            return np.concatenate([(pred - dT_obs).ravel(), reg])

        res_avg = least_squares(resid_avg, x0, bounds=(lb, ub), max_nfev=300)
        xa = res_avg.x
        alpha_p = xa[0:N_RACKS].tolist()
        k_sup = xa[N_RACKS:2 * N_RACKS].tolist()
        k_ret = xa[2 * N_RACKS:3 * N_RACKS].tolist()
        bias_rate = xa[3 * N_RACKS:4 * N_RACKS].tolist()
        k_adj = float(xa[4 * N_RACKS])

        # --- 1B. Independent Top-of-Rack Hotspot RC ODE (T_max) ---
        M0 = train.rack_temp_max_c[:-1][mask]
        M1 = train.rack_temp_max_c[1:][mask]
        dM_obs = (M1 - M0) / CONTROL_STEP_SEC

        m_alpha_p, m_k_sup, m_k_ret, m_k_avg, m_bias = [], [], [], [], []
        for r in range(N_RACKS):
            def resid_max(p: np.ndarray) -> np.ndarray:
                ap, ks, kr, ka, br = p
                pred = (
                    ap * Q[:, r]
                    + ks * fan_factor * (T_sup - M0[:, r])
                    + kr * (T_ret - M0[:, r])
                    + ka * (T0[:, r] - M0[:, r])
                    + br
                )
                # Gentle prior keeps cooling sensitivity physically present
                reg = 1e-4 * np.array([ap / 1e-4, ks / 3e-4, kr / 2e-4, ka / 1e-4])
                return np.concatenate([pred - dM_obs[:, r], reg])

            sol = least_squares(
                resid_max,
                x0=np.array([1.2e-4, 3.0e-4, 2.0e-4, 1.5e-4, 0.0]),
                bounds=([1.5e-5, 8.0e-5, 0.0, 0.0, -3.0e-3], [1.5e-3, 6.0e-3, 4.0e-3, 4.0e-3, 3.0e-3]),
                max_nfev=300,
            ).x
            m_alpha_p.append(float(sol[0]))
            m_k_sup.append(float(sol[1]))
            m_k_ret.append(float(sol[2]))
            m_k_avg.append(float(sol[3]))
            m_bias.append(float(sol[4]))

        # --- 1C. GPU Die Max Temperature Model (T_gpu_max) ---
        G0 = train.rack_gpu_max_c[:-1][mask]
        G1 = train.rack_gpu_max_c[1:][mask]
        P_r = train.rack_power_kw[:-1][mask]
        lam_gpu, r_gpu, gpu_bias = [], [], []
        for r in range(N_RACKS):
            def resid_gpu(p: np.ndarray) -> np.ndarray:
                lam, rg, bg = p
                eq = M0[:, r] + rg * P_r[:, r] + bg
                pred = (1.0 - lam) * G0[:, r] + lam * eq
                return pred - G1[:, r]

            sol = least_squares(
                resid_gpu,
                x0=np.array([0.25, 2.5, -10.0]),
                bounds=([0.05, 0.5, -40.0], [0.95, 8.0, 40.0]),
                max_nfev=250,
            ).x
            lam_gpu.append(float(sol[0]))
            r_gpu.append(float(sol[1]))
            gpu_bias.append(float(sol[2]))

        self.params = Phase1Params(
            fan_ref_pct=fan_ref,
            beta_fan=beta_fan,
            alpha_p=alpha_p,
            k_sup=k_sup,
            k_ret=k_ret,
            k_adj=k_adj,
            bias_rate=bias_rate,
            m_alpha_p=m_alpha_p,
            m_k_sup=m_k_sup,
            m_k_ret=m_k_ret,
            m_k_avg=m_k_avg,
            m_bias_rate=m_bias,
            lam_gpu=lam_gpu,
            r_gpu_c_per_kw=r_gpu,
            gpu_bias_c=gpu_bias,
        )
        return self.params

    def step(
        self,
        t_rack_avg_c: np.ndarray,
        t_rack_max_c: np.ndarray,
        t_rack_gpu_c: np.ndarray,
        rack_power_kw: np.ndarray,
        t_sup_c: float,
        t_ret_c: float,
        fan_pct: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance (T_avg, T_max, T_gpu_max) by one 5-minute step (10 x 30 s sub-steps)."""
        assert self.params is not None
        p = self.params
        a_p = np.asarray(p.alpha_p, dtype=np.float64)
        k_s = np.asarray(p.k_sup, dtype=np.float64)
        k_r = np.asarray(p.k_ret, dtype=np.float64)
        b = np.asarray(p.bias_rate, dtype=np.float64)
        k_a = p.k_adj
        w_sum = self.W.sum(axis=1)

        m_ap = np.asarray(p.m_alpha_p, dtype=np.float64)
        m_ks = np.asarray(p.m_k_sup, dtype=np.float64)
        m_kr = np.asarray(p.m_k_ret, dtype=np.float64)
        m_ka = np.asarray(p.m_k_avg, dtype=np.float64)
        m_b = np.asarray(p.m_bias_rate, dtype=np.float64)

        Q = self.heat_generation(rack_power_kw)
        fan_factor = float(np.clip(fan_pct / max(p.fan_ref_pct, 1.0), 0.35, 2.0) ** p.beta_fan)
        k_s_eff = k_s * fan_factor
        m_ks_eff = m_ks * fan_factor

        T = np.array(t_rack_avg_c, dtype=np.float64, copy=True)
        M = np.array(t_rack_max_c, dtype=np.float64, copy=True)
        dt = SUBSTEP_DT_SEC

        for _ in range(SUBSTEPS):
            # Coupled semi-implicit Euler update for T_avg
            inflow_adj = k_a * (self.W @ T)
            diag_t = k_s_eff + k_r + k_a * w_sum
            rhs_t = a_p * Q + k_s_eff * t_sup_c + k_r * t_ret_c + inflow_adj + b
            T = (T + dt * rhs_t) / (1.0 + dt * diag_t)

            # Independent semi-implicit Euler update for T_max hotspot
            diag_m = m_ks_eff + m_kr + m_ka
            rhs_m = m_ap * Q + m_ks_eff * t_sup_c + m_kr * t_ret_c + m_ka * T + m_b
            M = (M + dt * rhs_m) / (1.0 + dt * diag_m)

        T = np.clip(T, 10.0, 50.0)
        # Physical consistency: hotspot temperature cannot drop below rack mean
        M = np.clip(np.maximum(M, T), 10.0, 55.0)

        # GPU die max temperature
        lg = np.asarray(p.lam_gpu, dtype=np.float64)
        rg = np.asarray(p.r_gpu_c_per_kw, dtype=np.float64)
        bg = np.asarray(p.gpu_bias_c, dtype=np.float64)
        G_eq = M + rg * np.asarray(rack_power_kw, dtype=np.float64) + bg
        G = np.clip((1.0 - lg) * t_rack_gpu_c + lg * G_eq, 20.0, 105.0)
        return T, M, G

    def thermal_time_constants_min(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (tau_avg_min, tau_max_min) thermal time constants."""
        assert self.params is not None
        tau_avg = 1.0 / np.maximum(np.asarray(self.params.k_sup) + np.asarray(self.params.k_ret), 1e-8) / 60.0
        tau_max = 1.0 / np.maximum(
            np.asarray(self.params.m_k_sup) + np.asarray(self.params.m_k_ret) + np.asarray(self.params.m_k_avg),
            1e-8,
        ) / 60.0
        return tau_avg, tau_max
