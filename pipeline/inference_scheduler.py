"""Window-aware inference scheduler configuration.

Different models operate on different natural time windows:
  - Hotspot Detection (Model 1): 5-min tick batch (outputs +15m and +60m forecasts)
  - Anomaly Detection Task 1 (Server): 5-min tick batch
  - Anomaly Detection Task 2 (Plant Residual): requires >= 6 chronological 5-min steps (30 min rolling window)
  - Split CRAC + Chiller RL (16+2): sequential 5-min closed-loop step (needs prior state)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelWindowSpec:
    model_name: str
    step_minutes: int
    min_history_steps: int
    batch_preferred: bool


MODEL_WINDOWS: dict[str, ModelWindowSpec] = {
    "hotspot_detection": ModelWindowSpec("hotspot_detection", step_minutes=5, min_history_steps=1, batch_preferred=True),
    "anomaly_task1": ModelWindowSpec("anomaly_task1", step_minutes=5, min_history_steps=1, batch_preferred=True),
    "anomaly_task2": ModelWindowSpec("anomaly_task2", step_minutes=5, min_history_steps=6, batch_preferred=True),
    "split_rl_16_2": ModelWindowSpec("split_rl_16_2", step_minutes=5, min_history_steps=1, batch_preferred=False),
}
