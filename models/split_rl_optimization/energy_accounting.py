"""Dedicated Energy-Accounting Module for SEE DC Platform.

Strictly separates:
  - Measured aggregate cooling power (`logics_cooling_power_kw` from telemetry)
  - Simulated cooling-plant energy (Baseline vs Split RL 16+2, same physics & conditions)
  - Estimated component-level energies (CRAC fan/comp/base, chiller, pump, other)
  - Whole-Data-Center energy (IT load + Cooling plant) — NEVER mixed with cooling-only saving %!

Exact formulas:
  Energy (kWh)  = sum(Power (kW) * timestep_hours)     [timestep_hours = 5/60]
  Saved (kWh)   = Baseline_Energy - Optimized_Energy
  Saving (%)    = ((Baseline_Energy - Optimized_Energy) / Baseline_Energy) * 100
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from config.settings import STEP_HOURS


@dataclass
class EnergyAccumulator:
    dt_hours: float = STEP_HOURS
    baseline_cool_kwh: float = 0.0
    optimized_cool_kwh: float = 0.0
    it_kwh: float = 0.0
    measured_cool_kwh: float = 0.0
    comp_est_kwh: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    daily_base: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    daily_opt: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    def add_step(
        self,
        ts_day: str,
        baseline_p_cool_kw: float,
        optimized_p_cool_kw: float,
        it_kw: float,
        measured_p_cool_kw: float | None = None,
        components_kw: dict[str, float] | None = None,
        dt_hours: float | None = None,
    ) -> dict[str, float]:
        step_h = float(dt_hours) if (dt_hours is not None and dt_hours > 0) else self.dt_hours
        b_kwh = float(baseline_p_cool_kw) * step_h
        o_kwh = float(optimized_p_cool_kw) * step_h
        i_kwh = float(it_kw) * step_h
        s_kwh = b_kwh - o_kwh

        self.baseline_cool_kwh += b_kwh
        self.optimized_cool_kwh += o_kwh
        self.it_kwh += i_kwh
        if measured_p_cool_kw is not None:
            self.measured_cool_kwh += float(measured_p_cool_kw) * step_h
        if components_kw:
            for k, v in components_kw.items():
                self.comp_est_kwh[k] += float(v) * step_h

        self.daily_base[ts_day] += b_kwh
        self.daily_opt[ts_day] += o_kwh
        return {
            "baseline_cooling_kwh": b_kwh,
            "optimized_cooling_kwh": o_kwh,
            "saved_cooling_kwh": s_kwh,
            "saving_pct_step": (100.0 * s_kwh / b_kwh) if b_kwh > 0 else 0.0,
        }

    def summary(self) -> dict[str, Any]:
        saved_kwh = self.baseline_cool_kwh - self.optimized_cool_kwh
        saving_pct = (100.0 * saved_kwh / self.baseline_cool_kwh) if self.baseline_cool_kwh > 0 else 0.0
        dc_base = self.it_kwh + self.baseline_cool_kwh
        dc_opt = self.it_kwh + self.optimized_cool_kwh
        dc_saving_pct = (100.0 * (dc_base - dc_opt) / dc_base) if dc_base > 0 else 0.0

        daily = []
        cum_saved = 0.0
        for day in sorted(self.daily_base.keys()):
            db = self.daily_base[day]
            do = self.daily_opt[day]
            ds = db - do
            cum_saved += ds
            daily.append({
                "day": day,
                "baseline_cooling_kwh": round(db, 2),
                "optimized_cooling_kwh": round(do, 2),
                "saved_kwh": round(ds, 2),
                "saving_pct": round(100.0 * ds / db, 2) if db > 0 else 0.0,
                "cumulative_saved_kwh": round(cum_saved, 2),
            })

        return {
            "scope_note": "SIMULATED cooling-plant energy (NOT measured real-world actuation; per-CRAC wattmeters do not exist).",
            "baseline_cooling_kwh": round(self.baseline_cool_kwh, 2),
            "optimized_cooling_kwh": round(self.optimized_cool_kwh, 2),
            "total_saved_kwh": round(saved_kwh, 2),
            "total_saving_pct": round(saving_pct, 2),
            "measured_aggregate_cooling_kwh_ref": round(self.measured_cool_kwh, 2),
            "it_server_kwh_fixed": round(self.it_kwh, 2),
            "whole_dc_baseline_kwh": round(dc_base, 2),
            "whole_dc_optimized_kwh": round(dc_opt, 2),
            "whole_dc_saving_pct": round(dc_saving_pct, 2),
            "estimated_components_kwh": {k: round(v, 2) for k, v in self.comp_est_kwh.items()},
            "daily_savings": daily,
        }
