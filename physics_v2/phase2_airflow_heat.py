"""
Phase 2 (v2): Two-Stage Identifiable Supply/Return Air + Airflow + Heat Transfer.

Key scientific fix over v1:
  In v1, `c_fan_sup` exploded to `11.71 C` per 100% fan because `fan` and `comp`
  co-ramp (`r = 0.544`) and `75.7%` of training timestamps sit at `fan == 60.0%`.
  That created a fake "super-fan" loophole that RL could exploit!

  In v2, we perform a clean TWO-STAGE physically identifiable calibration:
    - Stage A (fan == 60.0% subset, 75.7% of data): cleanly identifies coil
      approach (`c_app`), CHW flow exponent (`gamma_flow`), DX compressor trim
      (`c_comp`), weather-gated free cooling (`c_fc_sup`), and outdoor gain
      (`c_out_sup`) with ZERO fan co-ramping confounding.
    - Stage B (full train set): bounds `c_fan_sup <= 2.0 C` per 100% fan and
      fits the return air enthalpy balance `T_ret = T_sup + Q / (m_dot * c_p)`
      where higher fan speed genuinely shrinks the air temperature rise `(T_ret - T_sup)`!

  Also explicitly supports `crac_capacity_factor` (default 1.0; e.g., 5/6 = 0.833
  during a simulated single-CRAC fault scenario).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import least_squares

from config import HARD_LIMITS, HEAT_DISSIPATION_RATIO
from data_loader import SplitDataset


@dataclass
class Phase2Params:
    """Calibrated parameters for Phase 2 (v2)."""
    fan_ref_pct: float
    flow_ref: float
    q_it_ref_kw: float
    t_chw_ref_c: float
    t_out_ref_c: float

    # Supply air coil model
    lam_sup: float
    b_sup: float
    c_app: float
    gamma_flow: float
    c_comp: float
    c_fan_sup: float       # strictly bounded <= 2.0 C per 100% fan (no super-fan bug!)
    c_fc_sup: float
    c_out_sup: float

    # Return air enthalpy balance model
    lam_ret: float
    dT_base: float
    c_it_air: float
    c_flow_ret: float
    c_chw_ret: float
    c_out_ret: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Phase2Params":
        return cls(**d)


def effective_free_cooling(
    fc_status: np.ndarray | float,
    t_out_c: np.ndarray | float,
    t_chw_sup_c: np.ndarray | float,
) -> np.ndarray | float:
    """Free cooling is physically valid only when T_out <= min(18 C, T_chw_sup - 1 C)."""
    allowed = (t_out_c <= HARD_LIMITS.fc_max_outdoor_c) & (
        t_out_c <= t_chw_sup_c - HARD_LIMITS.fc_min_approach_c
    )
    return np.where(allowed, np.clip(fc_status, 0.0, 1.0), 0.0)


class AirflowHeatTransferModel:
    """Phase 2 physics module: supply/return air loop & CRAC coil heat transfer."""

    def __init__(self, params: Phase2Params | None = None):
        self.params = params

    def fit(self, train: SplitDataset) -> Phase2Params:
        """Two-stage identifiable fit strictly on `train`."""
        mask = train.is_next_contiguous
        q_it = HEAT_DISSIPATION_RATIO * train.p_it_hall_kw[:-1][mask]
        fan = train.controls[:-1, 0][mask]
        comp = train.controls[:-1, 1][mask]
        fc = train.controls[:-1, 2][mask]
        chw_sup = train.controls[:-1, 3][mask]
        chw_flow = train.controls[:-1, 4][mask]
        t_out = train.t_out_c[:-1][mask]
        t_sup0 = train.t_sup_c[:-1][mask]
        t_sup1 = train.t_sup_c[1:][mask]
        t_ret0 = train.t_ret_c[:-1][mask]
        t_ret1 = train.t_ret_c[1:][mask]

        fan_ref = float(np.median(train.controls[:, 0]))
        flow_ref = float(np.median(train.controls[:, 4]))
        q_ref = float(np.median(HEAT_DISSIPATION_RATIO * train.p_it_hall_kw))
        t_chw_ref = float(np.median(train.controls[:, 3]))
        t_out_ref = float(np.median(train.t_out_c))

        q_rel = np.clip(q_it / q_ref, 0.2, 2.5)
        flow_rel = np.clip(chw_flow / flow_ref, 0.2, 2.5)
        fan_rel = np.clip(fan / fan_ref, 0.4, 2.0)
        fc_eff = effective_free_cooling(fc, t_out, chw_sup)
        fc_drive = np.maximum(0.0, chw_sup - t_out)

        # --- STAGE A: Identify supply coil physics on constant-fan rows (fan <= 60.5%) ---
        m_f60 = fan <= (fan_ref + 0.5)

        def resid_stage_a(x: np.ndarray) -> np.ndarray:
            lam, b_s, c_app, gam, c_c, c_fc, c_o = x
            eq = (
                chw_sup[m_f60] + b_s
                + c_app * q_rel[m_f60] * (flow_rel[m_f60] ** (-gam))
                - c_c * (comp[m_f60] / 100.0)
                - c_fc * fc_eff[m_f60] * fc_drive[m_f60]
                + c_o * (t_out[m_f60] - t_out_ref)
            )
            pred = (1.0 - lam) * t_sup0[m_f60] + lam * eq
            return pred - t_sup1[m_f60]

        res_a = least_squares(
            resid_stage_a,
            x0=np.array([0.12, 1.5, 3.0, 0.5, 8.0, 0.20, 0.04]),
            bounds=(
                [0.05, -2.0, 0.8, 0.15, 2.0, 0.02, 0.01],
                [0.65,  6.0, 8.0, 1.20, 16.0, 0.80, 0.18],
            ),
            max_nfev=400,
        )
        lam_s, b_s, c_app, gam, c_comp, c_fc_s, c_out_s = res_a.x

        # --- STAGE B: Fit bounded c_fan_sup (<= 2.0 C/100% fan) holding Stage A coil physics ---
        def resid_stage_b(x: np.ndarray) -> np.ndarray:
            c_f = x[0]
            eq = (
                chw_sup + b_s
                + c_app * q_rel * (flow_rel ** (-gam))
                - c_comp * (comp / 100.0)
                - c_f * ((fan - fan_ref) / 100.0)
                - c_fc_s * fc_eff * fc_drive
                + c_out_s * (t_out - t_out_ref)
            )
            pred = (1.0 - lam_s) * t_sup0 + lam_s * eq
            return pred - t_sup1

        c_fan_s = float(least_squares(resid_stage_b, x0=np.array([0.8]), bounds=([0.0], [2.0])).x[0])

        # --- Return air enthalpy balance: T_ret = T_sup + Q / (m_dot * c_p) ---
        def resid_ret(x: np.ndarray) -> np.ndarray:
            lam, dt0, c_it, c_fl, c_cw, c_o = x
            eq = (
                t_sup1 + dt0
                + c_it * (q_rel / fan_rel)
                - c_fl * np.log(flow_rel)
                + c_cw * (chw_sup - t_chw_ref)
                + c_o * (t_out - t_out_ref)
            )
            pred = (1.0 - lam) * t_ret0 + lam * eq
            return pred - t_ret1

        res_ret = least_squares(
            resid_ret,
            x0=np.array([0.15, 0.5, 4.0, 0.4, 0.1, 0.02]),
            bounds=(
                [0.05, -2.0, 1.5, 0.0, 0.0, 0.0],
                [0.65,  4.0, 9.0, 2.5, 0.8, 0.15],
            ),
            max_nfev=400,
        )
        lam_r, dt0, c_it, c_fl, c_cw, c_out_r = res_ret.x

        self.params = Phase2Params(
            fan_ref_pct=fan_ref,
            flow_ref=flow_ref,
            q_it_ref_kw=q_ref,
            t_chw_ref_c=t_chw_ref,
            t_out_ref_c=t_out_ref,
            lam_sup=float(lam_s),
            b_sup=float(b_s),
            c_app=float(c_app),
            gamma_flow=float(gam),
            c_comp=float(c_comp),
            c_fan_sup=c_fan_s,
            c_fc_sup=float(c_fc_s),
            c_out_sup=float(c_out_s),
            lam_ret=float(lam_r),
            dT_base=float(dt0),
            c_it_air=float(c_it),
            c_flow_ret=float(c_fl),
            c_chw_ret=float(c_cw),
            c_out_ret=float(c_out_r),
        )
        return self.params

    def step(
        self,
        t_sup_c: float,
        t_ret_c: float,
        p_it_hall_kw: float,
        controls: np.ndarray,
        t_out_c: float,
        crac_capacity_factor: float = 1.0,
    ) -> tuple[float, float, dict[str, float]]:
        """Advance (T_sup, T_ret) by one 5-minute step."""
        assert self.params is not None
        p = self.params
        fan_pct, comp_pct, fc_status, chw_sup_c, chw_flow = [float(x) for x in controls]
        cap = float(np.clip(crac_capacity_factor, 0.3, 1.2))

        q_it = HEAT_DISSIPATION_RATIO * float(p_it_hall_kw)
        q_rel = float(np.clip(q_it / max(p.q_it_ref_kw, 1.0), 0.2, 2.5))
        flow_rel = float(np.clip(chw_flow / max(p.flow_ref, 1.0), 0.2, 2.5))
        # Reduced CRAC capacity (e.g. unit fault) lowers effective hall airflow & cooling coil area
        fan_rel = float(np.clip((fan_pct * cap) / max(p.fan_ref_pct, 1.0), 0.35, 2.0))
        eff_comp = (comp_pct / 100.0) * cap
        fc_eff = float(effective_free_cooling(fc_status, t_out_c, chw_sup_c)) * cap
        fc_drive = max(0.0, chw_sup_c - t_out_c)

        t_sup_eq = (
            chw_sup_c + p.b_sup
            + p.c_app * (q_rel / cap) * (flow_rel ** (-p.gamma_flow))
            - p.c_comp * eff_comp
            - p.c_fan_sup * ((fan_pct * cap - p.fan_ref_pct) / 100.0)
            - p.c_fc_sup * fc_eff * fc_drive
            + p.c_out_sup * (t_out_c - p.t_out_ref_c)
        )
        next_t_sup = float(np.clip((1.0 - p.lam_sup) * t_sup_c + p.lam_sup * t_sup_eq, 10.0, 32.0))

        t_ret_eq = (
            next_t_sup + p.dT_base
            + p.c_it_air * (q_rel / fan_rel)
            - p.c_flow_ret * np.log(flow_rel)
            + p.c_chw_ret * (chw_sup_c - p.t_chw_ref_c)
            + p.c_out_ret * (t_out_c - p.t_out_ref_c)
        )
        next_t_ret = float(np.clip((1.0 - p.lam_ret) * t_ret_c + p.lam_ret * t_ret_eq, next_t_sup + 0.5, 45.0))

        return next_t_sup, next_t_ret, {
            "air_delta_t_c": next_t_ret - next_t_sup,
            "airflow_rel": fan_rel,
            "fc_effective": fc_eff,
        }
