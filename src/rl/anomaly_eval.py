"""Model 3 Task 2 (CatBoost_Residual) cooling-plant anomaly evaluator for offline test slices."""

from __future__ import annotations

import sys
from typing import Any

import joblib
import pandas as pd

from src.config.settings import MODEL3_BUNDLE_PATH, MODEL3_SCRIPT_DIR


def evaluate_model3_plant_anomalies(sub: pd.DataFrame) -> pd.DataFrame:
    """Run Model 3 Task 2 (cooling_plant_residual_anomaly) on a chronological test slice."""
    if len(sub) < 6 or not MODEL3_BUNDLE_PATH.exists():
        return pd.DataFrame()

    script_dir = str(MODEL3_SCRIPT_DIR.resolve())
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import model3_anomaly_detection as m3  # type: ignore

    bundle: dict[str, Any] = joblib.load(MODEL3_BUNDLE_PATH)
    res = m3.predict_anomalies(
        bundle,
        server_data=None,
        cooling_data=sub.reset_index(drop=True),
        top_k_features=3,
        max_records=len(sub),
    )
    items = res.get("cooling_plant_residual_anomaly", [])
    if not items:
        return pd.DataFrame()

    rows = []
    ts_vals = pd.to_datetime(sub["ts"], utc=True).reset_index(drop=True)
    for idx, item in enumerate(items):
        rows.append({
            "ts": ts_vals.iloc[idx],
            "anomaly_score": float(item["anomaly_score"]),
            "threshold_warn": float(item["threshold_warn"]),
            "threshold_crit": float(item["threshold_crit"]),
            "is_anomaly": bool(item["is_anomaly"]),
            "severity": str(item["severity"]),
            "explanation": str(item["explanation"]),
        })
    return pd.DataFrame(rows)
