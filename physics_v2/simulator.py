"""
Coupled 5-Phase Data Center Physics Simulator (v2).

Integrates:
  - Phase 1: Heat generation + T_avg RC ODE + independent T_max hotspot RC ODE
             + GPU die max temperature model (`ganglia_gpu_temp_max_c`)
  - Phase 2: Two-stage identifiable supply/return air & airflow heat transfer
             (no super-fan co-ramping loophole; supports unit-fault capacity factor)
  - Phase 3: Cubic fan affinity law + DX compressor power (-> logics_Tot_cdz_kw)
  - Phase 4: CHW return temp + pumps + Carnot-lift chiller COP
             (-> schneider_Temp_ritorno_c, Tot_qpompe_kw, Tot_chiller_kw)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RACK_IDS, RESULTS_DIR, RoomGeometry, load_room_geometry
from data_loader import SplitDataset
from phase1_rack_thermal import Phase1Params, RackThermalModel
from phase2_airflow_heat import AirflowHeatTransferModel, Phase2Params
from phase3_fan_compressor import FanCompressorEnergyModel, Phase3Params
from phase4_chiller_loop import ChillerLoopModel, Phase4Params


@dataclass
class SimState:
    """Complete physical state of the coupled data center simulator."""
    t_rack_avg_c: np.ndarray  # (6,) rack mean intake temp [C]
    t_rack_max_c: np.ndarray  # (6,) top-of-rack hotspot temp [C]
    t_rack_gpu_c: np.ndarray  # (6,) max GPU die temp per rack [C]
    t_sup_c: float            # CRAC supply air temp [C]
    t_ret_c: float            # CRAC return air temp [C]
    t_chw_ret_c: float        # Chilled-water return temp [C]

    def copy(self) -> "SimState":
        return SimState(
            t_rack_avg_c=self.t_rack_avg_c.copy(),
            t_rack_max_c=self.t_rack_max_c.copy(),
            t_rack_gpu_c=self.t_rack_gpu_c.copy(),
            t_sup_c=float(self.t_sup_c),
            t_ret_c=float(self.t_ret_c),
            t_chw_ret_c=float(self.t_chw_ret_c),
        )

    def is_finite(self) -> bool:
        return bool(
            np.isfinite(self.t_rack_avg_c).all()
            and np.isfinite(self.t_rack_max_c).all()
            and np.isfinite(self.t_rack_gpu_c).all()
            and np.isfinite(self.t_sup_c)
            and np.isfinite(self.t_ret_c)
            and np.isfinite(self.t_chw_ret_c)
        )


@dataclass
class StepOutput:
    """Physical outputs from one 5-minute coupled simulation step."""
    state: SimState
    p_cool_total_kw: float
    p_fan_kw: float
    p_comp_kw: float
    p_cdz_kw: float
    p_pump_kw: float
    p_chiller_kw: float
    p_other_kw: float
    cop_eff: float
    pue: float
    air_delta_t_c: float
    chw_delta_t_c: float
    fc_effective: float


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class DataCenterPhysicsSimulator:
    """Unified 5-Phase Data Center Physics Simulator (v2)."""

    def __init__(self, room: RoomGeometry | None = None):
        self.room = room if room is not None else load_room_geometry()
        self.phase1 = RackThermalModel(self.room.adjacency_weights)
        self.phase2 = AirflowHeatTransferModel()
        self.phase3 = FanCompressorEnergyModel()
        self.phase4 = ChillerLoopModel()

    def fit(self, train: SplitDataset, verbose: bool = True) -> None:
        if verbose:
            print("\n=== Calibrating 5-Phase Physics Simulator v2 (train split only) ===")
        self.phase1.fit(train)
        if verbose:
            tau_a, tau_m = self.phase1.thermal_time_constants_min()
            print(f"  Phase 1 (Rack RC+GPU): tau_avg=[{tau_a.min():.1f},{tau_a.max():.1f}] min, "
                  f"tau_max=[{tau_m.min():.1f},{tau_m.max():.1f}] min, "
                  f"R_gpu_mean={np.mean(self.phase1.params.r_gpu_c_per_kw):.2f} C/kW")

        self.phase2.fit(train)
        p2 = self.phase2.params
        if verbose:
            print(f"  Phase 2 (2-Stage Air): lam_sup={p2.lam_sup:.3f}, c_app={p2.c_app:.2f} C, "
                  f"c_comp={p2.c_comp:.2f} C, c_fan_sup={p2.c_fan_sup:.2f} C (bounded<=2.0!), "
                  f"c_fc={p2.c_fc_sup:.3f}, c_it_air={p2.c_it_air:.2f} C")

        self.phase3.fit(train)
        p3 = self.phase3.params
        if verbose:
            print(f"  Phase 3 (Fan+Comp): P_base={p3.p_cdz_base_kw:.2f} kW, "
                  f"P_fan@ref={p3.p_fan_ref_kw:.2f} kW, P_comp_lin={p3.p_comp_lin_kw:.2f} kW")

        self.phase4.fit(train)
        p4 = self.phase4.params
        if verbose:
            print(f"  Phase 4 (CHW+Chiller): P_pump_base={p4.p_pump_base_kw:.2f} kW, "
                  f"P_chiller_aux={p4.p_chiller_aux_kw:.2f} kW, c0={p4.c0_inv_cop:.4f}, "
                  f"c_lift={p4.c_lift:.5f}/C, c_fc={p4.c_fc_save:.5f}, P_other={p4.p_other_kw:.2f} kW")

    def state_from_dataset(self, ds: SplitDataset, idx: int) -> SimState:
        return SimState(
            t_rack_avg_c=ds.rack_temp_avg_c[idx].copy(),
            t_rack_max_c=ds.rack_temp_max_c[idx].copy(),
            t_rack_gpu_c=ds.rack_gpu_max_c[idx].copy(),
            t_sup_c=float(ds.t_sup_c[idx]),
            t_ret_c=float(ds.t_ret_c[idx]),
            t_chw_ret_c=float(ds.t_chw_ret_c[idx]),
        )

    def step(
        self,
        state: SimState,
        rack_power_kw: np.ndarray,
        p_it_hall_kw: float,
        controls: np.ndarray,
        t_out_c: float,
        crac_capacity_factor: float = 1.0,
    ) -> StepOutput:
        fan_pct = float(controls[0])
        comp_pct = float(controls[1])
        chw_sup_c = float(controls[3])
        chw_flow = float(controls[4])

        # Phase 2: Air loop (supply & return temperatures)
        next_t_sup, next_t_ret, air_info = self.phase2.step(
            state.t_sup_c, state.t_ret_c, p_it_hall_kw, controls, t_out_c,
            crac_capacity_factor=crac_capacity_factor,
        )

        # Phase 1: Rack thermal RC (T_avg, T_max hotspot, GPU max)
        eff_fan_for_racks = fan_pct * crac_capacity_factor
        next_t_avg, next_t_max, next_t_gpu = self.phase1.step(
            state.t_rack_avg_c, state.t_rack_max_c, state.t_rack_gpu_c,
            rack_power_kw, next_t_sup, next_t_ret, eff_fan_for_racks,
        )

        # Phase 3: CRAC Fan + DX Compressor power
        p_cdz, p_fan, p_comp = self.phase3.compute_power(
            fan_pct, comp_pct, next_t_sup, next_t_ret,
            crac_capacity_factor=crac_capacity_factor,
        )

        # Phase 4: CHW return temp + Pumps + Chiller plant
        next_t_chw_ret = self.phase4.step_chw_temp(
            state.t_chw_ret_c, p_it_hall_kw, next_t_ret, chw_sup_c, chw_flow
        )
        p_chiller, p_pump, p_other, cop_eff = self.phase4.compute_power(
            p_it_hall_kw, controls, t_out_c
        )

        p_cool_total = float(p_cdz + p_pump + p_chiller + p_other)
        pue = float((p_it_hall_kw + p_cool_total) / max(p_it_hall_kw, 1.0))

        return StepOutput(
            state=SimState(
                t_rack_avg_c=next_t_avg,
                t_rack_max_c=next_t_max,
                t_rack_gpu_c=next_t_gpu,
                t_sup_c=next_t_sup,
                t_ret_c=next_t_ret,
                t_chw_ret_c=next_t_chw_ret,
            ),
            p_cool_total_kw=p_cool_total,
            p_fan_kw=float(p_fan),
            p_comp_kw=float(p_comp),
            p_cdz_kw=float(p_cdz),
            p_pump_kw=float(p_pump),
            p_chiller_kw=float(p_chiller),
            p_other_kw=float(p_other),
            cop_eff=float(cop_eff),
            pue=pue,
            air_delta_t_c=float(air_info["air_delta_t_c"]),
            chw_delta_t_c=float(next_t_chw_ret - chw_sup_c),
            fc_effective=float(air_info["fc_effective"]),
        )

    def copy_with_jitter(self, rng: np.random.Generator, frac: float) -> "DataCenterPhysicsSimulator":
        """Create a domain-randomized copy for robustness testing & RL training."""
        if frac <= 0.0:
            return self

        def j(v: float) -> float:
            return float(v * rng.uniform(1.0 - frac, 1.0 + frac))

        def jl(vs: list[float]) -> list[float]:
            return [j(v) for v in vs]

        sim = DataCenterPhysicsSimulator(self.room)
        p1, p2, p3, p4 = self.phase1.params, self.phase2.params, self.phase3.params, self.phase4.params
        sim.phase1.params = Phase1Params(
            fan_ref_pct=p1.fan_ref_pct, beta_fan=p1.beta_fan,
            alpha_p=jl(p1.alpha_p), k_sup=jl(p1.k_sup), k_ret=jl(p1.k_ret),
            k_adj=j(p1.k_adj), bias_rate=p1.bias_rate,
            m_alpha_p=jl(p1.m_alpha_p), m_k_sup=jl(p1.m_k_sup), m_k_ret=jl(p1.m_k_ret),
            m_k_avg=jl(p1.m_k_avg), m_bias_rate=p1.m_bias_rate,
            lam_gpu=p1.lam_gpu, r_gpu_c_per_kw=jl(p1.r_gpu_c_per_kw), gpu_bias_c=p1.gpu_bias_c,
        )
        sim.phase2.params = Phase2Params(**{**p2.to_dict(), "c_app": j(p2.c_app), "c_comp": j(p2.c_comp), "c_it_air": j(p2.c_it_air)})
        sim.phase3.params = Phase3Params(**{**p3.to_dict(), "p_fan_ref_kw": j(p3.p_fan_ref_kw), "p_comp_lin_kw": j(p3.p_comp_lin_kw)})
        sim.phase4.params = Phase4Params(**{**p4.to_dict(), "c_lift": j(p4.c_lift), "c0_inv_cop": j(p4.c0_inv_cop), "p_pump_base_kw": j(p4.p_pump_base_kw)})
        return sim

    def validate(self, ds: SplitDataset) -> dict:
        """Validate 1-step & multi-step (30/60/120m) rollouts + full closed-loop block rollouts."""
        idxs = np.where(ds.is_next_contiguous)[0]
        p_tavg, p_tmax, p_tgpu = [], [], []
        p_tsup, p_tret, p_tchw = [], [], []
        p_cdz, p_pump, p_ch, p_cool = [], [], [], []

        for i in idxs:
            st0 = self.state_from_dataset(ds, i)
            out = self.step(st0, ds.rack_power_kw[i], float(ds.p_it_hall_kw[i]), ds.controls[i], float(ds.t_out_c[i]))
            p_tavg.append(out.state.t_rack_avg_c)
            p_tmax.append(out.state.t_rack_max_c)
            p_tgpu.append(out.state.t_rack_gpu_c)
            p_tsup.append(out.state.t_sup_c)
            p_tret.append(out.state.t_ret_c)
            p_tchw.append(out.state.t_chw_ret_c)
            p_cdz.append(out.p_cdz_kw)
            p_pump.append(out.p_pump_kw)
            p_ch.append(out.p_chiller_kw)
            p_cool.append(out.p_cool_total_kw)

        p_tavg, p_tmax, p_tgpu = np.asarray(p_tavg), np.asarray(p_tmax), np.asarray(p_tgpu)
        p_tsup, p_tret, p_tchw = np.asarray(p_tsup), np.asarray(p_tret), np.asarray(p_tchw)
        p_cdz, p_pump, p_ch, p_cool = np.asarray(p_cdz), np.asarray(p_pump), np.asarray(p_ch), np.asarray(p_cool)
        nxt = idxs + 1

        true_cool = ds.p_cool_total_kw[nxt]
        bias_kw = float(np.mean(p_cool - true_cool))
        metrics = {
            "split": ds.name,
            "n_steps": int(len(idxs)),
            "phase1_rack_avg_mae_c": _mae(ds.rack_temp_avg_c[nxt], p_tavg),
            "phase1_rack_avg_r2": _r2(ds.rack_temp_avg_c[nxt].ravel(), p_tavg.ravel()),
            "phase1_rack_max_mae_c": _mae(ds.rack_temp_max_c[nxt], p_tmax),
            "phase1_rack_max_rmse_c": _rmse(ds.rack_temp_max_c[nxt], p_tmax),
            "phase1_rack_max_r2": _r2(ds.rack_temp_max_c[nxt].ravel(), p_tmax.ravel()),
            "phase1_gpu_max_mae_c": _mae(ds.rack_gpu_max_c[nxt], p_tgpu),
            "phase1_gpu_max_r2": _r2(ds.rack_gpu_max_c[nxt].ravel(), p_tgpu.ravel()),
            "phase2_t_sup_mae_c": _mae(ds.t_sup_c[nxt], p_tsup),
            "phase2_t_sup_r2": _r2(ds.t_sup_c[nxt], p_tsup),
            "phase2_t_ret_mae_c": _mae(ds.t_ret_c[nxt], p_tret),
            "phase2_t_ret_r2": _r2(ds.t_ret_c[nxt], p_tret),
            "phase3_p_cdz_mae_kw": _mae(ds.p_cdz_kw[idxs], p_cdz),
            "phase3_p_cdz_r2": _r2(ds.p_cdz_kw[idxs], p_cdz),
            "phase4_t_chw_ret_mae_c": _mae(ds.t_chw_ret_c[nxt], p_tchw),
            "phase4_t_chw_ret_r2": _r2(ds.t_chw_ret_c[nxt], p_tchw),
            "phase4_p_pump_mae_kw": _mae(ds.p_pump_kw[idxs], p_pump),
            "phase4_p_chiller_mae_kw": _mae(ds.p_chiller_kw[idxs], p_ch),
            "phase4_p_chiller_r2": _r2(ds.p_chiller_kw[idxs], p_ch),
            "total_cool_real_mean_kw": float(np.mean(true_cool)),
            "total_cool_sim_mean_kw": float(np.mean(p_cool)),
            "total_cool_mae_kw": _mae(true_cool, p_cool),
            "total_cool_rmse_kw": _rmse(true_cool, p_cool),
            "total_cool_r2": _r2(true_cool, p_cool),
            "total_cool_bias_kw": bias_kw,
            "total_cool_bias_pct": 100.0 * bias_kw / max(float(np.mean(true_cool)), 1e-6),
        }

        # Multi-step open-loop rollouts (30m, 60m, 120m)
        episodes = ds.get_episodes(min_length=25)
        for label, H in [("30m", 6), ("60m", 12), ("120m", 24)]:
            e_avg, e_max, e_sup = [], [], []
            for s, e in episodes:
                for t0 in range(s, e - H, 6):
                    st = self.state_from_dataset(ds, t0)
                    for k in range(H):
                        st = self.step(st, ds.rack_power_kw[t0 + k], float(ds.p_it_hall_kw[t0 + k]), ds.controls[t0 + k], float(ds.t_out_c[t0 + k])).state
                    e_avg.append(np.abs(st.t_rack_avg_c - ds.rack_temp_avg_c[t0 + H]))
                    e_max.append(np.abs(st.t_rack_max_c - ds.rack_temp_max_c[t0 + H]))
                    e_sup.append(abs(st.t_sup_c - ds.t_sup_c[t0 + H]))
            metrics[f"rollout_{label}_rack_avg_mae_c"] = float(np.mean(e_avg))
            metrics[f"rollout_{label}_rack_max_mae_c"] = float(np.mean(e_max))
            metrics[f"rollout_{label}_t_sup_mae_c"] = float(np.mean(e_sup))

        # Full-block continuous closed-loop replay error (ZERO intermediate resets!)
        blk_e_avg, blk_e_max, blk_e_sup = [], [], []
        for s, e in episodes:
            st = self.state_from_dataset(ds, s)
            for k in range(s, e - 1):
                st = self.step(st, ds.rack_power_kw[k], float(ds.p_it_hall_kw[k]), ds.controls[k], float(ds.t_out_c[k])).state
                blk_e_avg.append(np.abs(st.t_rack_avg_c - ds.rack_temp_avg_c[k + 1]))
                blk_e_max.append(np.abs(st.t_rack_max_c - ds.rack_temp_max_c[k + 1]))
                blk_e_sup.append(abs(st.t_sup_c - ds.t_sup_c[k + 1]))
        metrics["full_block_rack_avg_mae_c"] = float(np.mean(blk_e_avg))
        metrics["full_block_rack_max_mae_c"] = float(np.mean(blk_e_max))
        metrics["full_block_t_sup_mae_c"] = float(np.mean(blk_e_sup))
        return metrics

    def monotonicity_check(self, ds: SplitDataset) -> dict[str, float]:
        """Verify 1-hour steady-state sensitivity to each control knob @ T_out=14 C."""
        mid = ds.n_steps // 2
        base_ctrl = np.median(ds.controls, axis=0)
        base_power = np.median(ds.rack_power_kw, axis=0)
        base_it = float(np.median(ds.p_it_hall_kw))
        t_out = 14.0

        def steady(ctrl: np.ndarray) -> StepOutput:
            st = self.state_from_dataset(ds, mid)
            out = None
            for _ in range(12):
                out = self.step(st, base_power, base_it, ctrl, t_out)
                st = out.state
            return out

        base = steady(base_ctrl)
        res = {}
        for idx, shift, lbl in [
            (0, +15.0, "fan_plus15pct"),
            (1, +25.0, "comp_plus25pct"),
            (2, +0.5, "fc_plus0.5_at_14C"),
            (3, +2.0, "chw_plus2C"),
            (4, +1000.0, "flow_plus1000"),
        ]:
            c = base_ctrl.copy()
            c[idx] += shift
            p = steady(c)
            res[f"{lbl}_dT_avg_c"] = round(float(p.state.t_rack_avg_c.mean() - base.state.t_rack_avg_c.mean()), 4)
            res[f"{lbl}_dT_max_c"] = round(float(p.state.t_rack_max_c.max() - base.state.t_rack_max_c.max()), 4)
            res[f"{lbl}_dT_sup_c"] = round(float(p.state.t_sup_c - base.state.t_sup_c), 4)
            res[f"{lbl}_dP_total_kw"] = round(float(p.p_cool_total_kw - base.p_cool_total_kw), 2)
        return res

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0",
            "rack_ids": RACK_IDS,
            "room": {
                "length_m": self.room.length_m,
                "width_m": self.room.width_m,
                "height_m": self.room.height_m,
                "crac_coords_verified": False,
            },
            "phase1": self.phase1.params.to_dict(),
            "phase2": self.phase2.params.to_dict(),
            "phase3": self.phase3.params.to_dict(),
            "phase4": self.phase4.params.to_dict(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    @classmethod
    def load(cls, path: Path) -> "DataCenterPhysicsSimulator":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        sim = cls()
        sim.phase1.params = Phase1Params.from_dict(d["phase1"])
        sim.phase2.params = Phase2Params.from_dict(d["phase2"])
        sim.phase3.params = Phase3Params.from_dict(d["phase3"])
        sim.phase4.params = Phase4Params.from_dict(d["phase4"])
        return sim

    def plot_validation(self, ds: SplitDataset, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        eps = ds.get_episodes(min_length=100)
        s, e = max(eps, key=lambda p: p[1] - p[0])
        n = min(288, e - s)

        st = self.state_from_dataset(ds, s)
        sim_tavg, sim_tmax, sim_tsup, sim_cool, sim_cdz = [], [], [], [], []
        for k in range(n):
            out = self.step(st, ds.rack_power_kw[s + k], float(ds.p_it_hall_kw[s + k]), ds.controls[s + k], float(ds.t_out_c[s + k]))
            st = out.state
            sim_tavg.append(float(st.t_rack_avg_c.mean()))
            sim_tmax.append(float(st.t_rack_max_c.max()))
            sim_tsup.append(out.state.t_sup_c)
            sim_cool.append(out.p_cool_total_kw)
            sim_cdz.append(out.p_cdz_kw)

        hrs = np.arange(n) * 5.0 / 60.0
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True)
        fig.suptitle(f"Physics Simulator v2 — Full Continuous Closed-Loop Replay ({ds.name.upper()}, ZERO resets)", fontweight="bold")
        axes[0, 0].plot(hrs, ds.rack_temp_avg_c[s:s + n].mean(axis=1), label="Real Mean Rack", lw=1.5)
        axes[0, 0].plot(hrs, sim_tavg, "--", label="Sim Mean Rack", lw=1.5)
        axes[0, 0].plot(hrs, ds.rack_temp_max_c[s:s + n].max(axis=1), alpha=0.8, label="Real Hotspot T_max", lw=1.3)
        axes[0, 0].plot(hrs, sim_tmax, ":", label="Sim Hotspot T_max", lw=1.5)
        axes[0, 0].set_ylabel("Temp (°C)")
        axes[0, 0].set_title("Phase 1: Rack Mean & Independent Hotspot RC")
        axes[0, 0].legend(fontsize=7.5)
        axes[0, 0].grid(alpha=0.3)

        axes[0, 1].plot(hrs, ds.t_sup_c[s:s + n], label="Real Supply Air", lw=1.5)
        axes[0, 1].plot(hrs, sim_tsup, "--", label="Sim Supply Air", lw=1.5)
        axes[0, 1].set_ylabel("Temp (°C)")
        axes[0, 1].set_title("Phase 2: 2-Stage Identifiable Supply Air")
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(alpha=0.3)

        axes[1, 0].plot(hrs, ds.p_cdz_kw[s:s + n], label="Real Tot_cdz_kw", lw=1.5)
        axes[1, 0].plot(hrs, sim_cdz, "--", label="Sim Fan + DX Comp", lw=1.5)
        axes[1, 0].set_xlabel("Hours")
        axes[1, 0].set_ylabel("Power (kW)")
        axes[1, 0].set_title("Phase 3: CRAC Fan + DX Compressor Power")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(alpha=0.3)

        axes[1, 1].plot(hrs, ds.p_cool_total_kw[s:s + n], label="Real Total Cooling", color="#111111", lw=1.5)
        axes[1, 1].plot(hrs, sim_cool, "--", label="Sim Total Cooling", color="#17becf", lw=1.5)
        axes[1, 1].set_xlabel("Hours")
        axes[1, 1].set_ylabel("Power (kW)")
        axes[1, 1].set_title("Phase 4: Coupled Total Cooling Power")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=140)
        plt.close(fig)
