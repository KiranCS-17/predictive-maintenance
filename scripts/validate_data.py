"""
Data registration and schema validation.

Loads engine_data.csv from data/, verifies expected columns and dtypes,
prints a registration summary for the workflow log and saves the same summary
to artifacts/validation_summary.txt so it can be published as a workflow artifact.
Run: python scripts/validate_data.py
"""
from __future__ import annotations

import sys

import pandas as pd

from config import (
    ARTIFACTS_DIR,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    RAW_DATA_FILE,
    TARGET_COLUMN,
    VALIDATION_SUMMARY_FILE,
)


def validate_dataset() -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Load CSV and enforce column names, dtypes, and basic quality checks."""
    if not RAW_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_DATA_FILE}. "
            "Place engine_data.csv under the data/ subfolder."
        )

    df = pd.read_csv(RAW_DATA_FILE)
    checks: list[tuple[str, str]] = []

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    checks.append(("All 7 expected columns present", "PASSED"))
    if extra:
        print(f"[WARN] Ignoring unexpected columns: {extra}")

    df = df[EXPECTED_COLUMNS].copy()

    non_numeric = [c for c in FEATURE_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric sensor columns: {non_numeric}")
    checks.append(("All six sensor columns are numeric", "PASSED"))

    if df.isnull().any().any():
        raise ValueError("Null values detected; run prepare_data.py after imputation strategy.")
    checks.append(("No missing values", "PASSED"))

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(f"{TARGET_COLUMN} must be binary (0/1).")
    checks.append(("Target is binary (0/1)", "PASSED"))

    negative = [c for c in FEATURE_COLUMNS if (df[c] < 0).any()]
    if negative:
        raise ValueError(f"Negative sensor readings in: {negative}")
    checks.append(("No negative sensor readings", "PASSED"))

    checks.append((f"Duplicate rows: {int(df.duplicated().sum())}", "INFO"))
    return df, checks


def build_registration_summary(df: pd.DataFrame, checks: list[tuple[str, str]]) -> str:
    """Human-readable summary for reports and workflow logs."""
    lines = [
        "=" * 60,
        "PREDICTIVE MAINTENANCE - DATA REGISTRATION SUMMARY",
        "=" * 60,
        f"Source file : data/{RAW_DATA_FILE.name}",
        f"Rows        : {len(df):,}",
        f"Columns     : {len(df.columns)}",
        "",
        "Column list:",
        *[f"  - {col} ({df[col].dtype})" for col in df.columns],
        "",
        "Checks:",
        *[f"  [{status}] {name}" for name, status in checks],
        "",
        "Target distribution (0 = normal, 1 = maintenance):",
        *[f"  {k}: {v:,}" for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()],
        f"Maintenance-positive rate: {df[TARGET_COLUMN].mean() * 100:.2f}%",
        "=" * 60,
        "VALIDATION: PASSED",
        "=" * 60,
    ]
    return "\n".join(lines)


def main() -> int:
    try:
        df, checks = validate_dataset()
    except Exception as exc:  # noqa: BLE001 — CLI entrypoint
        print(f"VALIDATION: FAILED - {exc}", file=sys.stderr)
        return 1
    summary = build_registration_summary(df, checks)
    print(summary)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_SUMMARY_FILE.write_text(summary + "\n", encoding="utf-8")
    print(f"Summary saved -> {VALIDATION_SUMMARY_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
