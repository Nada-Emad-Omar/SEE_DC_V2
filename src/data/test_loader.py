"""Official unseen TEST dataset loader for Offline Test Set Explorer."""

from __future__ import annotations

import pandas as pd

from src.config.settings import TEST_DATASET_PATH


def load_test_dataset() -> pd.DataFrame:
    """Load and normalize the official 3,375-row unseen Marconi100 test split."""
    if not TEST_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Official test dataset not found: {TEST_DATASET_PATH}. "
            "Ensure `marconi100_test_cooling_all_281h.csv.gz` is in `datasets/`."
        )
    df = pd.read_csv(TEST_DATASET_PATH, compression="gzip")
    df = df[df["split"] == "test"].copy()
    df["ts_dt"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts_dt").drop_duplicates("ts_dt").reset_index(drop=True)
    df["ym"] = df["ts_dt"].dt.strftime("%Y-%m")
    df["month_label"] = df["ts_dt"].dt.strftime("%b %Y (%Y-%m)")
    df["day"] = df["ts_dt"].dt.strftime("%Y-%m-%d")
    return df
