"""Inference wrapper for Model 1 Hotspot Detection (15m & 60m delta forecaster).

Reuses the trained monotone LightGBM bundle produced by `train_hotspot_model.py`.
Does NOT fabricate confidence scores (LightGBM point forecast does not output calibrated
probabilities). Severity uses explicit ASHRAE-grounded thresholds:
  - NORMAL: pred_temp_c < 27.0 C
  - WARN:   27.0 <= pred_temp_c < 30.0 C
  - CRIT:   pred_temp_c >= 30.0 C
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.settings import HOTSPOT_HARD_C, HOTSPOT_WARN_C, get_paths


class HotspotDetector:
    def __init__(self, bundle_path: Path | None = None) -> None:
        self.bundle_path = bundle_path or get_paths()["hotspot_artifact"]
        if not self.bundle_path.exists():
            raise FileNotFoundError(
                f"Hotspot model artifact not found: {self.bundle_path}. "
                "Run `uv run python -m models.hotspot_detection.train_hotspot_model` first."
            )
        self.bundle: dict[str, Any] = joblib.load(self.bundle_path)
        self.model_version: str = self.bundle["model_version"]
        self.feature_cols: list[str] = self.bundle["feature_cols"]
        self.train_medians: dict[str, float] = self.bundle["train_medians"]
        self.clip_bounds: dict[str, tuple[float, float]] = self.bundle["clip_bounds"]
        self.models: dict[int, Any] = self.bundle["models"]
        self.horizons_min: list[int] = self.bundle["horizons_min"]

    def predict_frame(self, df_servers: pd.DataFrame, scenario_id: str) -> list[tuple[Any, ...]]:
        """Return DB-ready tuples for `hotspot_predictions` (for all horizons)."""
        if df_servers.empty:
            return []
        X = df_servers.copy()
        for c in self.feature_cols:
            if c not in X.columns:
                X[c] = float(self.train_medians[c])
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(float(self.train_medians[c]))
        for c, (lo, hi) in self.clip_bounds.items():
            if c in X.columns:
                X[c] = X[c].clip(lo, hi)

        X_mat = X[self.feature_cols].astype(np.float32)
        amb = pd.to_numeric(df_servers["ipmi_ambient"], errors="coerce").fillna(23.0).to_numpy(dtype=np.float64)
        ts_vals = df_servers["ts"].tolist()
        rack_vals = df_servers["rack_id"].astype(int).tolist()
        srv_vals = df_servers["server_id"].astype(int).tolist()

        out_rows: list[tuple[Any, ...]] = []
        for hz in self.horizons_min:
            pred_delta = self.models[hz].predict(X_mat).astype(np.float64)
            pred_abs = amb + pred_delta
            for i in range(len(df_servers)):
                pt = float(pred_abs[i])
                is_hs = pt >= HOTSPOT_WARN_C
                sev = "CRIT" if pt >= HOTSPOT_HARD_C else ("WARN" if pt >= HOTSPOT_WARN_C else "NORMAL")
                out_rows.append((
                    scenario_id,
                    ts_vals[i],
                    rack_vals[i],
                    srv_vals[i],
                    int(hz),
                    round(float(amb[i]), 3),
                    round(pt, 3),
                    round(float(pred_delta[i]), 4),
                    bool(is_hs),
                    sev,
                    self.model_version,
                ))
        return out_rows
