"""
Model evaluation figures saved to artifacts/model_eval/.

- model_comparison.png   accuracy / precision / recall / F1 per algorithm
- cv_vs_test_f1.png      cross-validation F1 vs hold-out F1 (over/under-fit check)
- roc_curves.png         ROC curve and AUC for every algorithm
- confusion_matrix_best.png
- feature_importance_best.png
- threshold_tradeoff_best.png  precision / recall / F1 as the alert threshold moves
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from config import ARTIFACTS_DIR, FEATURE_COLUMNS

EVAL_DIR = ARTIFACTS_DIR / "model_eval"

DISPLAY_NAMES = {
    "decision_tree": "Decision Tree",
    "bagging": "Bagging",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
}


def _label(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def _plot_comparison(runs: list[dict], best_name: str, out: Path) -> None:
    rows = []
    for r in runs:
        for metric, key in (
            ("Accuracy", "test_accuracy"),
            ("Precision", "test_precision"),
            ("Recall", "test_recall"),
            ("F1", "test_f1"),
        ):
            rows.append({"Model": _label(r["model_name"]), "Metric": metric, "Score": r[key]})
    frame = pd.DataFrame(rows)
    plt.figure(figsize=(11, 5.5))
    ax = sns.barplot(data=frame, x="Model", y="Score", hue="Metric", palette="Set2")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Test-set metrics by algorithm (selected: {_label(best_name)})")
    ax.set_ylabel("Score (0-1, higher is better)")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=1)
    plt.legend(loc="upper center", ncol=4, frameon=False)
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def _plot_cv_vs_test(runs: list[dict], out: Path) -> None:
    names = [_label(r["model_name"]) for r in runs]
    cv = [r["cv_best_f1"] for r in runs]
    test = [r["test_f1"] for r in runs]
    x = np.arange(len(names))
    plt.figure(figsize=(10, 5))
    plt.bar(x - 0.2, cv, width=0.4, label="Cross-validation F1 (training data)")
    plt.bar(x + 0.2, test, width=0.4, label="Hold-out test F1 (unseen data)")
    for i, (c, t) in enumerate(zip(cv, test)):
        plt.text(i - 0.2, c + 0.005, f"{c:.2f}", ha="center", fontsize=8)
        plt.text(i + 0.2, t + 0.005, f"{t:.2f}", ha="center", fontsize=8)
    plt.xticks(x, names)
    plt.ylim(0.6, 0.85)
    plt.ylabel("F1 score")
    plt.title("Generalisation check: similar bars mean no over-fitting")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def _plot_roc(fitted: dict, X_test: pd.DataFrame, y_test: pd.Series, runs: list[dict], out: Path) -> None:
    auc_by_name = {r["model_name"]: r["test_roc_auc"] for r in runs}
    plt.figure(figsize=(7, 6))
    for name, model in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        plt.plot(fpr, tpr, label=f"{_label(name)} (AUC = {auc_by_name[name]:.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.50)")
    plt.xlabel("False positive rate (normal engines wrongly flagged)")
    plt.ylabel("True positive rate (maintenance cases caught)")
    plt.title("ROC curves: ranking quality of each algorithm")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def _plot_confusion(model, name: str, X_test: pd.DataFrame, y_test: pd.Series, out: Path) -> None:
    cm = confusion_matrix(y_test, model.predict(X_test))
    labels = np.array(
        [
            [f"True normal\n{cm[0, 0]}", f"False alarm\n{cm[0, 1]}"],
            [f"Missed maintenance\n{cm[1, 0]}", f"Caught maintenance\n{cm[1, 1]}"],
        ]
    )
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False,
                xticklabels=["Predicted normal (0)", "Predicted maintenance (1)"],
                yticklabels=["Actual normal (0)", "Actual maintenance (1)"])
    plt.title(f"Confusion matrix - {_label(name)} on {len(y_test):,} test engines")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def _plot_importance(model, name: str, out: Path) -> None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return
    order = np.argsort(importances)
    plt.figure(figsize=(8, 4.5))
    plt.barh(np.array(FEATURE_COLUMNS)[order], importances[order], color="steelblue")
    for i, v in enumerate(importances[order]):
        plt.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=9)
    plt.xlabel("Share of total importance")
    plt.title(f"Which sensors drive {_label(name)} decisions")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def _plot_threshold(model, name: str, X_test: pd.DataFrame, y_test: pd.Series, out: Path) -> None:
    proba = model.predict_proba(X_test)[:, 1]
    thresholds = np.linspace(0.30, 0.80, 51)
    prec, rec, f1 = [], [], []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        prec.append(precision_score(y_test, pred, zero_division=0))
        rec.append(recall_score(y_test, pred, zero_division=0))
        f1.append(f1_score(y_test, pred, zero_division=0))
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, prec, label="Precision (alerts that are correct)")
    plt.plot(thresholds, rec, label="Recall (maintenance cases caught)")
    plt.plot(thresholds, f1, label="F1 (balance)", linewidth=2.5)
    plt.axvline(0.5, color="grey", linestyle="--", label="Default threshold 0.50")
    plt.xlabel("Alert threshold on predicted probability of maintenance")
    plt.ylabel("Score")
    plt.title(f"{_label(name)}: moving the alert threshold trades recall for precision")
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()


def refresh_comparison_from_log() -> None:
    """Redraw the comparison chart from experiment_log.json without retraining."""
    import json

    log = json.loads((ARTIFACTS_DIR / "experiment_log.json").read_text(encoding="utf-8"))
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    _plot_comparison(log["runs"], log["selected_model"], EVAL_DIR / "model_comparison.png")


def save_model_diagnostics(
    fitted: dict,
    best_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    runs: list[dict],
) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    best = fitted[best_name]
    _plot_comparison(runs, best_name, EVAL_DIR / "model_comparison.png")
    _plot_cv_vs_test(runs, EVAL_DIR / "cv_vs_test_f1.png")
    _plot_roc(fitted, X_test, y_test, runs, EVAL_DIR / "roc_curves.png")
    _plot_confusion(best, best_name, X_test, y_test, EVAL_DIR / "confusion_matrix_best.png")
    _plot_importance(best, best_name, EVAL_DIR / "feature_importance_best.png")
    _plot_threshold(best, best_name, X_test, y_test, EVAL_DIR / "threshold_tradeoff_best.png")
    print(f"Model diagnostics written to {EVAL_DIR}")
