"""Configuration and relative path resolution for portable SEE DC App."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(APP_ROOT / ".env", override=False)

POLICY_VERSION = "pol_split_a1_32c_fc4"
STEP_HOURS = 5.0 / 60.0

TEST_DATASET_PATH = Path(
    os.getenv("TEST_DATASET_PATH") or (APP_ROOT / "datasets" / "marconi100_test_cooling_all_281h.csv.gz")
)
CKPT_DIR = APP_ROOT / "checkpoints" / "active_a1_11_55"
CRAC_CKPT = CKPT_DIR / "pol_split_a1_32c_fc4_crac16.npz"
CHW_CKPT = CKPT_DIR / "pol_split_a1_32c_fc4_chw2.npz"
PROFILE_CFG = CKPT_DIR / "profile_config.json"

PHYSICS_DIR = APP_ROOT / "physics_v2"
PHYSICS_PARAMS = PHYSICS_DIR / "physics_params_v2.json"

MODEL1_METRICS_PATH = APP_ROOT / "models" / "hotspot_detection" / "artifacts" / "metrics_summary.json"
MODEL3_BUNDLE_PATH = APP_ROOT / "models" / "anomaly_detection" / "artifacts" / "model3_anomaly_detector_final.joblib"
MODEL3_SCRIPT_DIR = APP_ROOT / "models" / "anomaly_detection" / "artifacts"
MODEL3_MANIFEST_PATH = APP_ROOT / "models" / "anomaly_detection" / "artifacts" / "model_manifest.json"


def is_valid_database_url(url: str | None) -> bool:
    """Return True if a PostgreSQL URI is present and not a placeholder."""
    if not url:
        return False
    s = url.strip()
    if not s or "YOUR_PROJECT_REF" in s or "YOUR_PASSWORD" in s:
        return False
    return s.startswith("postgresql://") or s.startswith("postgres://")


def get_env_database_url() -> str:
    """Return DATABASE_URL from environment if configured (non-placeholder)."""
    raw = os.getenv("DATABASE_URL", "").strip()
    return raw if is_valid_database_url(raw) else ""
