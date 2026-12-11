"""
Model building with hyperparameter tuning and experiment logging.

Compares Decision Tree, Bagging, Random Forest, AdaBoost, Gradient Boosting,
and XGBoost (if installed). Saves the best test-F1 estimator and experiment log.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    ARTIFACTS_DIR,
    BEST_MODEL_FILE,
    EXPERIMENT_LOG_FILE,
    FEATURE_COLUMNS,
    GRID_SEARCH_LOG_FILE,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_DATA_FILE,
    TRAIN_DATA_FILE,
)

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TRAIN_DATA_FILE.exists() or not TEST_DATA_FILE.exists():
        raise FileNotFoundError(
            "Train/test artifacts missing. Run prepare_data.py first."
        )
    train = pd.read_csv(TRAIN_DATA_FILE)
    test = pd.read_csv(TEST_DATA_FILE)
    return train, test


def build_model_grid() -> dict:
    """Define estimators and GridSearchCV parameter grids."""
    models: dict = {
        "decision_tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10],
            },
        ),
        "bagging": (
            BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
            ),
            {"n_estimators": [25, 50, 100], "max_samples": [0.7, 1.0]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 20],
                "min_samples_split": [2, 5],
            },
        ),
        "adaboost": (
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
            ),
            {"n_estimators": [50, 100, 150], "learning_rate": [0.05, 0.1, 1.0]},
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "n_estimators": [100, 150],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 5],
            },
        ),
    }
    if HAS_XGB:
        models["xgboost"] = (
            XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
            {
                "n_estimators": [100, 200],
                "max_depth": [4, 6],
                "learning_rate": [0.05, 0.1],
            },
        )
    return models


def train_and_select(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[object, dict]:
    """
    GridSearchCV on each family; pick winner by test F1.

    Strategy note: stratified data is moderately imbalanced (~63% class 1).
    F1 is preferred over accuracy because missing maintenance (FN) is costly.
    """
    models = build_model_grid()
    experiment_runs: list[dict] = []
    fitted: dict[str, object] = {}
    best_estimator = None
    best_metrics: dict | None = None
    best_name = ""
    best_score = -1.0

    for name, (estimator, param_grid) in models.items():
        n_candidates = 1
        for values in param_grid.values():
            n_candidates *= len(values)
        print(f"\n--- Tuning: {name} ({n_candidates} combinations x 3 folds) ---")
        search = GridSearchCV(
            estimator,
            param_grid,
            cv=3,
            scoring="f1",
            n_jobs=-1,
            verbose=0,
        )
        started = time.perf_counter()
        search.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started

        y_pred = search.predict(X_test)
        y_proba = search.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        cv = search.cv_results_
        combinations = [
            {
                "params": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v))
                           for k, v in cv["params"][i].items()},
                "mean_cv_f1": float(cv["mean_test_score"][i]),
                "std_cv_f1": float(cv["std_test_score"][i]),
                "fold_f1": [float(cv[f"split{f}_test_score"][i]) for f in range(3)],
                "mean_fit_seconds": float(cv["mean_fit_time"][i]),
                "rank": int(cv["rank_test_score"][i]),
            }
            for i in range(len(cv["params"]))
        ]
        for combo in combinations:
            print(f"  rank {combo['rank']:>2} | CV F1 {combo['mean_cv_f1']:.4f} "
                  f"(+/- {combo['std_cv_f1']:.4f}) | {combo['params']}")

        metrics = {
            "model_name": name,
            "param_grid": {k: [str(v) for v in vals] for k, vals in param_grid.items()},
            "n_candidates": n_candidates,
            "fit_seconds": round(fit_seconds, 2),
            "all_combinations": combinations,
            "best_params": search.best_params_,
            "cv_best_f1": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, y_proba)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "classification_report": classification_report(y_test, y_pred),
        }
        experiment_runs.append(metrics)
        fitted[name] = search.best_estimator_
        print(f"Best params: {search.best_params_}")
        print(f"Test F1: {metrics['test_f1']:.4f} | ROC-AUC: {metrics['test_roc_auc']:.4f}")

        if metrics["test_f1"] > best_score:
            best_score = metrics["test_f1"]
            best_estimator = search.best_estimator_
            best_metrics = metrics
            best_name = name

    assert best_estimator is not None and best_metrics is not None

    from model_diagnostics import save_model_diagnostics

    save_model_diagnostics(fitted, best_name, X_test, y_test, experiment_runs)

    log_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "train_file": str(TRAIN_DATA_FILE.relative_to(TRAIN_DATA_FILE.parents[1])),
        "test_file": str(TEST_DATA_FILE.relative_to(TEST_DATA_FILE.parents[1])),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_columns": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "total_combinations": sum(r["n_candidates"] for r in experiment_runs),
        "selected_model": best_name,
        "runs": experiment_runs,
        "winner": best_metrics,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with EXPERIMENT_LOG_FILE.open("w", encoding="utf-8") as fh:
        json.dump(log_payload, fh, indent=2)

    grid_rows = [
        {"algorithm": run["model_name"], "rank": c["rank"], "params": json.dumps(c["params"]),
         "mean_cv_f1": round(c["mean_cv_f1"], 4), "std_cv_f1": round(c["std_cv_f1"], 4),
         "fold1_f1": round(c["fold_f1"][0], 4), "fold2_f1": round(c["fold_f1"][1], 4),
         "fold3_f1": round(c["fold_f1"][2], 4), "mean_fit_seconds": round(c["mean_fit_seconds"], 2)}
        for run in experiment_runs for c in run["all_combinations"]
    ]
    pd.DataFrame(grid_rows).to_csv(GRID_SEARCH_LOG_FILE, index=False)
    print(f"Grid-search log ({len(grid_rows)} combinations) -> {GRID_SEARCH_LOG_FILE}")

    joblib.dump(best_estimator, BEST_MODEL_FILE)
    print(f"\nSaved best model ({best_name}) -> {BEST_MODEL_FILE}")
    print(f"Experiment log -> {EXPERIMENT_LOG_FILE}")

    return best_estimator, log_payload


def main() -> int:
    train, test = load_splits()
    print(f"Loaded train split: {TRAIN_DATA_FILE} ({len(train):,} rows)")
    print(f"Loaded test split : {TEST_DATA_FILE} ({len(test):,} rows)")
    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]
    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN]

    _, log_payload = train_and_select(X_train, y_train, X_test, y_test)
    print("\n=== WINNER ===")
    print(json.dumps(log_payload["winner"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
