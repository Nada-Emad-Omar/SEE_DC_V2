"""
Phase 4 (v2): Chilled-Water Loop + Pump Power + Thermodynamic Chiller Plant.

Calibrated directly against real Marconi100 sub-meters:
  - CHW return temp: `schneider_Temp_ritorno_c`
  - CHW pump power:  `logics_Tot_qpompe_kw`
  - Chiller power:   `logics_Tot_chiller_kw`  (81% of total cooling energy!)

Uses physically grounded Carnot temperature-lift COP modeling:
  inv_COP = c0 + c_lift * lift_pos + c_quad * lift_pos^2 - c_fc * fc_eff * fc_drive
            - c_flow * ln(flow_rel)
where `lift_pos = max(0, (T_out - T_chw_sup) + lift_offset)`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import least_squares

from config import HEAT_DISSIPATION_RATIO
from data_loader import SplitDataset
from phase2_airflow_heat import effective_free_cooling


@dataclass
class Phase4Params:
    """Calibrated parameters for Phase 4 (v2)."""
    q_it_ref_kw: float
    flow_ref: float
    t_chw_ref_c: float

    # CHW return temp loop
    lam_chw: float
    dT_chw_base_c: float
    k_q_chw: float
    k_ret_chw: float
    k_flow_chw: float

    # CHW pump power
    p_pump_base_kw: float
    p_pump_var_kw: float
    k_q_pump: float

    # Chiller plant Carnot-lift COP model
    p_chiller_aux_kw: float
    c0_inv_cop: float
    lift_offset_c: float
    c_lift: float
    c_lift_quad: float
    c_fc_save: float
    c_flow_save: float
    c_comp_load: float

    # Residual aux overhead
    p_other_kw: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Phase4Params":
        return cls(**d)


class ChillerLoopModel:
    """Phase 4 physics module: chilled-water loop, pumps, and chiller plant."""

    def __init__(self, params: Phase4Params | None = None):
        self.params = params

    def fit(self, train: SplitDataset) -> Phase4Params:
        """Calibrate CHW loop, pumps, and chiller plant strictly on `train`."""
        q_it_all = HEAT_DISSIPATION_RATIO * train.p_it_hall_kw
        q_ref = float(np.median(q_it_all))
        flow_ref = float(np.median(train.controls[:, 4]))
        t_chw_ref = float(np.median(train.controls[:, 3]))

        # 4A. CHW return temp loop
        mask = train.is_next_contiguous
        q_rel_m = np.clip(q_it_all[:-1][mask] / q_ref, 0.2, 2.5)
        flow_rel_m = np.clip(train.controls[:-1, 4][mask] / flow_ref, 0.2, 2.5)
        t_chw_sup_m = train.controls[:-1, 3][mask]
        t_ret_air_m = train.t_ret_c[:-1][mask]
        t_cw0 = train.t_chw_ret_c[:-1][mask]
        t_cw1 = train.t_chw_ret_c[1:][mask]

        def resid_chw(x: np.ndarray) -> np.ndarray:
            lam, dt0, k_q, k_r, k_f = x
            eq = (
                t_chw_sup_m + dt0
                + k_q * (q_rel_m / flow_rel_m)
                + k_r * (t_ret_air_m - t_chw_sup_m)
                - k_f * np.log(flow_rel_m)
            )
            return (1.0 - lam) * t_cw0 + lam * eq - t_cw1

        lam_chw, dt_chw0, k_q_chw, k_ret_chw, k_flow_chw = least_squares(
            resid_chw,
            x0=np.array([0.15, 2.0, 1.0, 0.35, 0.2]),
            bounds=([0.05, 0.0, 0.2, 0.0, 0.0], [0.65, 6.0, 6.0, 0.8, 2.5]),
            max_nfev=300,
        ).x

        # 4B. CHW pump power (fixed primary + small VFD secondary share)
        flow_rel = np.clip(train.controls[:, 4] / flow_ref, 0.2, 2.5)
        q_rel = np.clip(q_it_all / q_ref, 0.2, 2.5)
        y_pump = train.p_pump_kw
        A_pump = np.column_stack([np.ones_like(y_pump), flow_rel ** 3, q_rel - 1.0])
        p_pump_base, p_pump_var, k_q_pump = least_squares(
            lambda p: A_pump @ p - y_pump,
            x0=np.array([20.0, 2.0, 6.0]),
            bounds=([12.0, 0.5, 0.0], [28.0, 12.0, 25.0]),
            max_nfev=200,
        ).x

        # 4C. Thermodynamic chiller Carnot-lift model
        t_out = train.t_out_c
        t_chw_sup = train.controls[:, 3]
        fc_eff = effective_free_cooling(train.controls[:, 2], t_out, t_chw_sup)
        comp = np.clip(train.controls[:, 1] / 100.0, 0.0, 1.0)
        y_chiller = train.p_chiller_kw
        lift_offset = 15.0

        def resid_ch(x: np.ndarray) -> np.ndarray:
            p_aux, c0, c_l, c_lq, c_fc, c_fl, c_cp = x
            lift_pos = np.maximum(0.0, (t_out - t_chw_sup) + lift_offset)
            fc_drive = np.maximum(0.0, t_chw_sup - t_out)
            inv_cop = (
                c0
                + c_l * lift_pos
                + c_lq * (lift_pos ** 2)
                - c_fc * fc_eff * fc_drive
                - c_fl * np.log(flow_rel)
                + c_cp * comp
            )
            inv_cop = np.maximum(0.06, inv_cop)
            return (p_aux + q_it_all * inv_cop) - y_chiller

        p_ch_aux, c0, c_l, c_lq, c_fc, c_fl, c_cp = least_squares(
            resid_ch,
            x0=np.array([50.0, 0.06, 0.012, 0.00005, 0.005, 0.015, 0.02]),
            bounds=(
                [20.0, 0.04, 0.005, 0.0,    0.001, 0.0,   0.0],
                [100.0, 0.18, 0.025, 0.0005, 0.025, 0.08,  0.25],
            ),
            max_nfev=400,
        ).x

        p_other = float(np.clip(np.median(train.p_other_kw), 0.0, 15.0))

        self.params = Phase4Params(
            q_it_ref_kw=q_ref,
            flow_ref=flow_ref,
            t_chw_ref_c=t_chw_ref,
            lam_chw=float(lam_chw),
            dT_chw_base_c=float(dt_chw0),
            k_q_chw=float(k_q_chw),
            k_ret_chw=float(k_ret_chw),
            k_flow_chw=float(k_flow_chw),
            p_pump_base_kw=float(p_pump_base),
            p_pump_var_kw=float(p_pump_var),
            k_q_pump=float(k_q_pump),
            p_chiller_aux_kw=float(p_ch_aux),
            c0_inv_cop=float(c0),
            lift_offset_c=lift_offset,
            c_lift=float(c_l),
            c_lift_quad=float(c_lq),
            c_fc_save=float(c_fc),
            c_flow_save=float(c_fl),
            c_comp_load=float(c_cp),
            p_other_kw=p_other,
        )
        return self.params

    def step_chw_temp(
        self,
        t_chw_ret_c: float,
        p_it_hall_kw: float,
        t_ret_air_c: float,
        chw_sup_c: float,
        chw_flow: float,
    ) -> float:
        """Advance chilled-water return temperature by one 5-minute step."""
        assert self.params is not None
        p = self.params
        q_rel = np.clip((HEAT_DISSIPATION_RATIO * p_it_hall_kw) / max(p.q_it_ref_kw, 1.0), 0.2, 2.5)
        flow_rel = np.clip(chw_flow / max(p.flow_ref, 1.0), 0.2, 2.5)
        eq = (
            chw_sup_c + p.dT_chw_base_c
            + p.k_q_chw * (q_rel / flow_rel)
            + p.k_ret_chw * (t_ret_air_c - chw_sup_c)
            - p.k_flow_chw * np.log(flow_rel)
        )
        return float(np.clip((1.0 - p.lam_chw) * t_chw_ret_c + p.lam_chw * eq, chw_sup_c + 1.0, 38.0))

    def compute_power(
        self,
        p_it_hall_kw: np.ndarray | float,
        controls: np.ndarray,
        t_out_c: np.ndarray | float,
    ) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float, np.ndarray | float]:
        """Compute (P_chiller, P_pump, P_other, COP_eff)."""
        assert self.params is not None
        p = self.params
        comp_pct = controls[..., 1]
        fc_status = controls[..., 2]
        chw_sup_c = controls[..., 3]
        chw_flow = controls[..., 4]

        q_it = HEAT_DISSIPATION_RATIO * p_it_hall_kw
        q_rel = np.clip(q_it / max(p.q_it_ref_kw, 1.0), 0.2, 2.5)
        flow_rel = np.clip(chw_flow / max(p.flow_ref, 1.0), 0.2, 2.5)

        p_pump = np.maximum(5.0, p.p_pump_base_kw + p.p_pump_var_kw * (flow_rel ** 3) + p.k_q_pump * (q_rel - 1.0))

        fc_eff = effective_free_cooling(fc_status, t_out_c, chw_sup_c)
        comp = np.clip(comp_pct / 100.0, 0.0, 1.0)
        lift_pos = np.maximum(0.0, (t_out_c - chw_sup_c) + p.lift_offset_c)
        fc_drive = np.maximum(0.0, chw_sup_c - t_out_c)
        inv_cop = np.clip(
            p.c0_inv_cop
            + p.c_lift * lift_pos
            + p.c_lift_quad * (lift_pos ** 2)
            - p.c_fc_save * fc_eff * fc_drive
            - p.c_flow_save * np.log(flow_rel)
            + p.c_comp_load * comp,
            0.08, 1.0,
        )
        p_chiller = np.maximum(20.0, p.p_chiller_aux_kw + q_it * inv_cop)
        cop_eff = q_it / np.maximum(p_chiller, 1.0)
        p_other = np.full_like(p_chiller, p.p_other_kw) if isinstance(p_chiller, np.ndarray) else p.p_other_kw
        return p_chiller, p_pump, p_other, cop_eff
