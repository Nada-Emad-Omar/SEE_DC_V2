"""Read-only inference wrapper around the existing Model 3 Anomaly Detection bundle.

Reuses WITHOUT modifying or retraining:
  team_data_v2/02_for_Youmna_Model2_Cooling_and_Model3_Anomaly/
    AnomalyDetection/model3_results_final/saved_models/model3_anomaly_detector_final.joblib

Dual tasks:
  1. `server_telemetry_anomaly`      -> Ensemble_PCA_Context (15 features)
  2. `cooling_plant_residual_anomaly` -> CatBoost_Residual (21 features, 30m history)
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.settings import PLATFORM_ROOT, get_paths

log = logging.getLogger("anomaly_detector")


class AnomalyDetector:
    MODEL_VERSION = "model3_final_dual_task"

    def __init__(self, bundle_path: Path | str | None = None) -> None:
        paths = get_paths()
        if bundle_path is not None and str(bundle_path).strip() != "":
            bp = Path(bundle_path)
            resolved = (bp if bp.is_absolute() else (PLATFORM_ROOT / bp)).resolve()
        else:
            resolved = paths["model3_bundle"].resolve()

        if not resolved.exists():
            raise FileNotFoundError(f"Model 3 bundle not found: {resolved}")
        if not resolved.is_file():
            raise ValueError(
                f"Model 3 bundle path must be a file, not a directory: {resolved} "
                "(check MODEL3_BUNDLE_PATH in .env)."
            )

        self.bundle_path = resolved
        log.info("Loading Model 3 anomaly bundle: %s", self.bundle_path)

        # Import original helper functions/classes read-only from artifacts/
        script_dir = str(paths["model3_script_dir"].resolve())
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import model3_anomaly_detection as m3  # type: ignore

        self._m3 = m3
        self.bundle: dict[str, Any] = joblib.load(self.bundle_path)
        self.supported_tasks = list(self.bundle["supported_tasks"])
        self.task2_min_history: int = int(
            self.bundle.get("task2_plant_residual", {}).get("required_history_steps", 6)
        )

    def score_servers(self, df_servers: pd.DataFrame, scenario_id: str) -> list[tuple[Any, ...]]:
        """Score server telemetry rows via Task 1 (`Ensemble_PCA_Context`)."""
        if df_servers.empty:
            return []
        res = self._m3.predict_anomalies(
            self.bundle,
            server_data=df_servers,
            cooling_data=None,
            top_k_features=4,
            max_records=len(df_servers),
        )
        rows: list[tuple[Any, ...]] = []
        for idx, item in enumerate(res["server_telemetry_anomaly"]):
            r_src = df_servers.iloc[idx]
            rack_id = int(r_src["rack_id"]) if "rack_id" in r_src and pd.notna(r_src["rack_id"]) else None
            srv_id = int(r_src["server_id"]) if "server_id" in r_src and pd.notna(r_src["server_id"]) else None
            rows.append((
                scenario_id,
                r_src["ts"],
                "server_telemetry_anomaly",
                item["affected_system"],
                rack_id,
                srv_id,
                float(item["anomaly_score"]),
                float(item["threshold_warn"]),
                float(item["threshold_crit"]),
                bool(item["is_anomaly"]),
                str(item["severity"]),
                str(item["explanation"]),
                json.dumps(item["most_influential_features"]),
                self.MODEL_VERSION,
            ))
        return rows

    def score_cooling_plant(self, df_cooling: pd.DataFrame, scenario_id: str) -> list[tuple[Any, ...]]:
        """Score room/plant rows via Task 2 (`CatBoost_Residual`, requires >= 6 chronological rows)."""
        if df_cooling.empty or len(df_cooling) < 1:
            return []
        res = self._m3.predict_anomalies(
            self.bundle,
            server_data=None,
            cooling_data=df_cooling,
            top_k_features=4,
            max_records=len(df_cooling),
        )
        rows: list[tuple[Any, ...]] = []
        for idx, item in enumerate(res["cooling_plant_residual_anomaly"]):
            r_src = df_cooling.iloc[idx]
            rows.append((
                scenario_id,
                r_src["ts"],
                "cooling_plant_residual_anomaly",
                "cooling_plant",
                None,
                None,
                float(item["anomaly_score"]),
                float(item["threshold_warn"]),
                float(item["threshold_crit"]),
                bool(item["is_anomaly"]),
                str(item["severity"]),
                str(item["explanation"]),
                json.dumps(item.get("most_influential_features", [])),
                self.MODEL_VERSION,
            ))
        return rows
