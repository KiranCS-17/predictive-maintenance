"""
Data preparation for model training.

- Loads from data/engine_data.csv
- Cleans anomalies (documented business rules)
- Stratified 80/20 train/test split
- Writes artifacts/train.csv and artifacts/test.csv for downstream jobs
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Allow running as script from repo root or scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_FILE,
    TARGET_COLUMN,
    TEST_DATA_FILE,
    TEST_SIZE,
    TRAIN_DATA_FILE,
)


def load_and_clean() -> pd.DataFrame:
    """
    Load sensor data and apply light cleaning.

    Insight-driven rules:
    - No missing values in source (verified at registration).
    - One extreme coolant temperature (~195°C) is capped at 99th percentile
      to reduce leverage from a single sensor spike without dropping the row.
    - Duplicate rows are removed if any exist.
    """
    df = pd.read_csv(RAW_DATA_FILE)
    df = df.drop_duplicates()

    cool_cap = df["Coolant temp"].quantile(0.99)
    hot_mask = df["Coolant temp"] > cool_cap
    if hot_mask.any():
        print(
            f"[CLEAN] Capping {hot_mask.sum()} Coolant temp outlier(s) "
            f"above {cool_cap:.2f}°C to {cool_cap:.2f}°C"
        )
        df.loc[hot_mask, "Coolant temp"] = cool_cap

    return df


def split_and_persist(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split preserves ~63% maintenance labels in both sets."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train = pd.concat([X_train, y_train], axis=1)
    test = pd.concat([X_test, y_test], axis=1)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_DATA_FILE, index=False)
    test.to_csv(TEST_DATA_FILE, index=False)

    print(f"Train rows: {len(train):,} -> {TRAIN_DATA_FILE}")
    print(f"Test rows : {len(test):,} -> {TEST_DATA_FILE}")
    print(f"Train maintenance rate: {y_train.mean():.4f}")
    print(f"Test maintenance rate : {y_test.mean():.4f}")

    return train, test


def main() -> int:
    df = load_and_clean()
    split_and_persist(df)
    print("Data preparation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
