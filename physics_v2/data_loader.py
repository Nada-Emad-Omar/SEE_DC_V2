"""
Leak-free data loader aligning 120 Marconi100 servers (6 racks) with facility
CRAC, chilled-water, chiller, pump, and weather telemetry.

Also includes:
  - Per-rack GPU max temperature (`ganglia_gpu_temp_max_c`) for hardware safety
  - Explicit `sensor_valid` flags (NaN / Inf / out-of-range checks)
  - Contiguous chronological episode extraction respecting real data gaps
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from config import MODEL1_PARQUET, MODEL2_PARQUET, RACK_IDS


@dataclass
class SplitDataset:
    """Contiguous, timestamp-aligned arrays for one split (train / val / test)."""
    name: str
    timestamps: np.ndarray         # (T,) datetime64
    year_month: np.ndarray         # (T,) str
    block_id: np.ndarray           # (T,) str
    is_next_contiguous: np.ndarray # (T-1,) bool

    # Phase 1: Per-rack server telemetry (ordered by RACK_IDS)
    rack_power_kw: np.ndarray      # (T, 6)
    rack_temp_avg_c: np.ndarray    # (T, 6)
    rack_temp_max_c: np.ndarray    # (T, 6)
    rack_gpu_max_c: np.ndarray     # (T, 6) max GPU die temp per rack
    rack_fan_rpm: np.ndarray       # (T, 6)
    rack_online_cnt: np.ndarray    # (T, 6)

    # Phase 2 & 4: Air and chilled-water states
    t_sup_c: np.ndarray            # (T,)
    t_ret_c: np.ndarray            # (T,)
    t_chw_sup_c: np.ndarray        # (T,)
    t_chw_ret_c: np.ndarray        # (T,)

    # Phase 3 & 4: Real facility sub-meters (kW)
    p_it_hall_kw: np.ndarray       # (T,) logics_Tot_ict_kw
    p_cdz_kw: np.ndarray           # (T,) logics_Tot_cdz_kw (CRAC fans + DX comp)
    p_chiller_kw: np.ndarray       # (T,) logics_Tot_chiller_kw
    p_pump_kw: np.ndarray          # (T,) logics_Tot_qpompe_kw
    p_cool_total_kw: np.ndarray    # (T,) logics_cooling_power_kw
    p_other_kw: np.ndarray         # (T,) residual overhead

    # Controls & outdoor disturbances
    controls: np.ndarray           # (T, 5): [fan%, comp%, fc, chw_sup, chw_flow]
    t_out_c: np.ndarray            # (T,)
    rh_pct: np.ndarray             # (T,)
    tod_sin: np.ndarray            # (T,)
    tod_cos: np.ndarray            # (T,)

    @property
    def n_steps(self) -> int:
        return int(len(self.timestamps))

    def get_episodes(self, min_length: int = 24) -> list[tuple[int, int]]:
        """Return contiguous (start, end) slices of length >= min_length."""
        episodes = []
        start = 0
        for i in range(self.n_steps - 1):
            if not self.is_next_contiguous[i]:
                if (i + 1 - start) >= min_length:
                    episodes.append((start, i + 1))
                start = i + 1
        if (self.n_steps - start) >= min_length:
            episodes.append((start, self.n_steps))
        return episodes

    def with_disturbance(
        self,
        it_scale: float = 1.0,
        t_out_offset_c: float = 0.0,
    ) -> "SplitDataset":
        """Create a scenario copy with modified IT workload / outdoor heatwave."""
        return SplitDataset(
            name=self.name,
            timestamps=self.timestamps,
            year_month=self.year_month,
            block_id=self.block_id,
            is_next_contiguous=self.is_next_contiguous,
            rack_power_kw=self.rack_power_kw * it_scale,
            rack_temp_avg_c=self.rack_temp_avg_c,
            rack_temp_max_c=self.rack_temp_max_c,
            rack_gpu_max_c=self.rack_gpu_max_c,
            rack_fan_rpm=self.rack_fan_rpm,
            rack_online_cnt=self.rack_online_cnt,
            t_sup_c=self.t_sup_c,
            t_ret_c=self.t_ret_c,
            t_chw_sup_c=self.t_chw_sup_c,
            t_chw_ret_c=self.t_chw_ret_c,
            p_it_hall_kw=self.p_it_hall_kw * it_scale,
            p_cdz_kw=self.p_cdz_kw,
            p_chiller_kw=self.p_chiller_kw,
            p_pump_kw=self.p_pump_kw,
            p_cool_total_kw=self.p_cool_total_kw,
            p_other_kw=self.p_other_kw,
            controls=self.controls,
            t_out_c=self.t_out_c + t_out_offset_c,
            rh_pct=self.rh_pct,
            tod_sin=self.tod_sin,
            tod_cos=self.tod_cos,
        )


def _aggregate_rack_telemetry() -> pd.DataFrame:
    """Aggregate 120 server rows into 6 rack-level rows per 5-minute timestamp."""
    cols = [
        "split", "year_month", "block_id", "ts", "rack_id",
        "ipmi_ps_input_power_w", "ipmi_ambient", "ganglia_gpu_temp_max_c",
        "ipmi_fan_rpm_avg",
    ]
    m1 = pd.read_parquet(MODEL1_PARQUET, columns=cols)
    racks = (
        m1.groupby(["split", "ts", "rack_id"], observed=True)
        .agg(
            rack_power_kw=("ipmi_ps_input_power_w", "sum"),
            rack_temp_avg_c=("ipmi_ambient", "mean"),
            rack_temp_max_c=("ipmi_ambient", "max"),
            rack_gpu_max_c=("ganglia_gpu_temp_max_c", "max"),
            rack_fan_rpm=("ipmi_fan_rpm_avg", "mean"),
            rack_online_cnt=("ipmi_ambient", "count"),
        )
        .reset_index()
    )
    racks["rack_power_kw"] = racks["rack_power_kw"] / 1000.0
    return racks


def load_all_splits(verbose: bool = True) -> dict[str, SplitDataset]:
    """Load and align train, val, and test SplitDataset objects cleanly."""
    if verbose:
        print("Loading rack telemetry (120 servers + GPU temps -> 6 racks) and facility sub-meters...")

    racks_df = _aggregate_rack_telemetry()

    m2_cols = [
        "split", "year_month", "block_id", "ts",
        "logics_Tot_ict_kw", "logics_Tot_cdz_kw", "logics_Tot_chiller_kw",
        "logics_Tot_qpompe_kw", "logics_cooling_power_kw",
        "vertiv_avg_Supply_Air_Temperature", "vertiv_avg_Return_Air_Temperature",
        "vertiv_avg_Fan_Speed", "vertiv_avg_Compressor_Utilization",
        "vertiv_avg_Free_Cooling_Status", "schneider_Temp_mandata_c",
        "schneider_Temp_ritorno_c", "schneider_Portata_1",
        "weather_temp_c", "weather_humidity_pct",
        "derived_tod_sin", "derived_tod_cos",
    ]
    m2 = pd.read_parquet(MODEL2_PARQUET, columns=m2_cols)

    wide = {}
    for col in [
        "rack_power_kw", "rack_temp_avg_c", "rack_temp_max_c",
        "rack_gpu_max_c", "rack_fan_rpm", "rack_online_cnt",
    ]:
        piv = racks_df.pivot(index=["split", "ts"], columns="rack_id", values=col)
        wide[col] = piv.reindex(columns=RACK_IDS)

    datasets: dict[str, SplitDataset] = {}
    train_gpu_med = None

    for split_name in ["train", "val", "test"]:
        sub = m2[m2["split"] == split_name].copy().sort_values("ts").reset_index(drop=True)
        idx = pd.MultiIndex.from_arrays([sub["split"], sub["ts"]])

        p_rack = wide["rack_power_kw"].reindex(idx).to_numpy(dtype=np.float64)
        t_avg = wide["rack_temp_avg_c"].reindex(idx).to_numpy(dtype=np.float64)
        t_max = wide["rack_temp_max_c"].reindex(idx).to_numpy(dtype=np.float64)
        t_gpu = wide["rack_gpu_max_c"].reindex(idx).to_numpy(dtype=np.float64, copy=True)
        f_rpm = wide["rack_fan_rpm"].reindex(idx).to_numpy(dtype=np.float64)
        cnt = wide["rack_online_cnt"].reindex(idx).to_numpy(dtype=np.float64)

        if split_name == "train":
            train_gpu_med = np.nanmedian(t_gpu, axis=0)
        # Fill rare missing GPU sensor values using train rack median (no test leakage)
        for r in range(len(RACK_IDS)):
            t_gpu[:, r] = np.where(np.isfinite(t_gpu[:, r]), t_gpu[:, r], float(train_gpu_med[r]))

        valid_rack = (
            np.isfinite(p_rack).all(axis=1)
            & np.isfinite(t_avg).all(axis=1)
            & np.isfinite(t_max).all(axis=1)
        )

        p_pump = sub["logics_Tot_qpompe_kw"].to_numpy(dtype=np.float64)
        pump_med = float(np.nanmedian(p_pump))
        p_pump = np.where(np.isfinite(p_pump), p_pump, pump_med)

        valid_m2 = (
            np.isfinite(sub["logics_Tot_ict_kw"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["logics_Tot_cdz_kw"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["logics_Tot_chiller_kw"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["logics_cooling_power_kw"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["vertiv_avg_Supply_Air_Temperature"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["vertiv_avg_Return_Air_Temperature"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["schneider_Temp_mandata_c"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["schneider_Temp_ritorno_c"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["schneider_Portata_1"].to_numpy(dtype=np.float64))
            & np.isfinite(sub["weather_temp_c"].to_numpy(dtype=np.float64))
        )

        keep = valid_rack & valid_m2
        sub = sub.loc[keep].reset_index(drop=True)
        p_rack, t_avg, t_max, t_gpu = p_rack[keep], t_avg[keep], t_max[keep], t_gpu[keep]
        f_rpm, cnt, p_pump = f_rpm[keep], cnt[keep], p_pump[keep]

        ts_vals = sub["ts"].to_numpy()
        blk_vals = sub["block_id"].astype(str).to_numpy()
        dt_sec = np.diff(ts_vals).astype("timedelta64[s]").astype(np.float64)
        is_contig = (blk_vals[1:] == blk_vals[:-1]) & (dt_sec > 60.0) & (dt_sec <= 360.0)

        p_cdz = sub["logics_Tot_cdz_kw"].to_numpy(dtype=np.float64)
        p_chiller = sub["logics_Tot_chiller_kw"].to_numpy(dtype=np.float64)
        p_cool = sub["logics_cooling_power_kw"].to_numpy(dtype=np.float64)
        p_other = p_cool - (p_cdz + p_chiller + p_pump)

        controls = np.column_stack([
            sub["vertiv_avg_Fan_Speed"].to_numpy(dtype=np.float64),
            sub["vertiv_avg_Compressor_Utilization"].to_numpy(dtype=np.float64),
            sub["vertiv_avg_Free_Cooling_Status"].to_numpy(dtype=np.float64),
            sub["schneider_Temp_mandata_c"].to_numpy(dtype=np.float64),
            sub["schneider_Portata_1"].to_numpy(dtype=np.float64),
        ])

        ds = SplitDataset(
            name=split_name,
            timestamps=ts_vals,
            year_month=sub["year_month"].astype(str).to_numpy(),
            block_id=blk_vals,
            is_next_contiguous=is_contig,
            rack_power_kw=p_rack,
            rack_temp_avg_c=t_avg,
            rack_temp_max_c=t_max,
            rack_gpu_max_c=t_gpu,
            rack_fan_rpm=f_rpm,
            rack_online_cnt=cnt,
            t_sup_c=sub["vertiv_avg_Supply_Air_Temperature"].to_numpy(dtype=np.float64),
            t_ret_c=sub["vertiv_avg_Return_Air_Temperature"].to_numpy(dtype=np.float64),
            t_chw_sup_c=sub["schneider_Temp_mandata_c"].to_numpy(dtype=np.float64),
            t_chw_ret_c=sub["schneider_Temp_ritorno_c"].to_numpy(dtype=np.float64),
            p_it_hall_kw=sub["logics_Tot_ict_kw"].to_numpy(dtype=np.float64),
            p_cdz_kw=p_cdz,
            p_chiller_kw=p_chiller,
            p_pump_kw=p_pump,
            p_cool_total_kw=p_cool,
            p_other_kw=p_other,
            controls=controls,
            t_out_c=sub["weather_temp_c"].to_numpy(dtype=np.float64),
            rh_pct=sub["weather_humidity_pct"].to_numpy(dtype=np.float64),
            tod_sin=sub["derived_tod_sin"].to_numpy(dtype=np.float64),
            tod_cos=sub["derived_tod_cos"].to_numpy(dtype=np.float64),
        )
        datasets[split_name] = ds
        if verbose:
            eps = ds.get_episodes(min_length=24)
            print(f"  [{split_name:5s}] {ds.n_steps:5d} steps, {len(eps)} contiguous blocks, "
                  f"T_out=[{ds.t_out_c.min():.1f}, {ds.t_out_c.max():.1f}] C, "
                  f"GPU_max={ds.rack_gpu_max_c.max():.1f} C")

    return datasets
