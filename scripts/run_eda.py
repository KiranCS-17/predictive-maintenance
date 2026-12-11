"""
Exploratory Data Analysis helper — saves figures to artifacts/eda/ for reports.

Produces univariate, bivariate, and multivariate plots plus a text insights file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ARTIFACTS_DIR, RAW_DATA_FILE, TARGET_COLUMN  # noqa: E402

EDA_DIR = ARTIFACTS_DIR / "eda"


def run_eda() -> None:
    df = pd.read_csv(RAW_DATA_FILE)
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Class balance ---
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    plt.figure(figsize=(5.5, 4))
    ax = counts.rename({0: "Normal (0)", 1: "Maintenance (1)"}).plot(
        kind="bar", color=["seagreen", "indianred"], rot=0
    )
    ax.bar_label(ax.containers[0], labels=[f"{c:,} ({c / len(df):.0%})" for c in counts])
    ax.set_title("Class balance of Engine Condition")
    ax.set_ylabel("Number of engines")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "class_balance.png", dpi=140)
    plt.close()

    # --- Univariate: distributions ---
    features = [c for c in df.columns if c != TARGET_COLUMN]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for ax, col in zip(axes, features, strict=True):
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(f"Univariate: {col}")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "univariate_histograms.png", dpi=120)
    plt.close(fig)

    # --- Bivariate: sensors vs target (boxplots) ---
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for ax, col in zip(axes, features, strict=True):
        sns.boxplot(
            data=df, x=TARGET_COLUMN, y=col, hue=TARGET_COLUMN, ax=ax, palette="Set2", legend=False
        )
        ax.set_xlabel("Engine Condition (0=normal, 1=maintenance)")
        ax.set_title(f"Bivariate: {col} vs condition")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "bivariate_boxplots.png", dpi=120)
    plt.close(fig)

    # --- Multivariate: correlation heatmap ---
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Multivariate: Pearson correlation matrix")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "multivariate_correlation.png", dpi=120)
    plt.close()

    # Text insights for CI artifact
    target_corr = corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(key=abs, ascending=False)
    insights_path = EDA_DIR / "eda_insights.txt"
    lines = [
        "EDA INSIGHTS (auto-generated)",
        f"Rows: {len(df)}",
        f"Target balance: {df[TARGET_COLUMN].value_counts().to_dict()}",
        "Strongest linear associations with maintenance flag:",
    ]
    for name, val in target_corr.items():
        lines.append(f"  - {name}: r={val:.4f}")
    lines.append(
        "Engine rpm shows the largest separation: lower RPM tends to co-occur "
        "with maintenance flag (1) in this dataset."
    )
    insights_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"EDA artifacts written to {EDA_DIR}")


if __name__ == "__main__":
    run_eda()
