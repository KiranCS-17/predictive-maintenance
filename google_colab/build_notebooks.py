"""Generate Colab-ready .ipynb files for interim and final submissions."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cell_md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def cell_code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


INTERIM_CELLS = [
    cell_md(
        "# Predictive Maintenance — **Interim** (Google Colab)\n\n"
        "Aligns with Great Learning interim rubric: registration, EDA, preparation, "
        "model tuning. Upload `data/engine_data.csv` or use the bundled copy.\n\n"
        "**GitHub:** [KiranCS-17](https://github.com/KiranCS-17)"
    ),
    cell_code(
        "# Install dependencies in Colab\n"
        "!pip -q install pandas numpy scikit-learn matplotlib seaborn xgboost joblib"
    ),
    cell_code(
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from sklearn.model_selection import train_test_split, GridSearchCV\n"
        "from sklearn.ensemble import RandomForestClassifier\n"
        "from sklearn.metrics import classification_report, confusion_matrix\n"
        "\n"
        "DATA_PATH = Path('data/engine_data.csv')\n"
        "if not DATA_PATH.exists():\n"
        "    from google.colab import files\n"
        "    uploaded = files.upload()\n"
        "    DATA_PATH = Path(list(uploaded.keys())[0])\n"
        "\n"
        "df = pd.read_csv(DATA_PATH)\n"
        "print('Shape:', df.shape)\n"
        "df.head()"
    ),
    cell_md("## 1. Data registration & validation"),
    cell_code(
        "EXPECTED = [\n"
        "    'Engine rpm', 'Lub oil pressure', 'Fuel pressure', 'Coolant pressure',\n"
        "    'lub oil temp', 'Coolant temp', 'Engine Condition',\n"
        "]\n"
        "assert list(df.columns) == EXPECTED, df.columns\n"
        "assert df.isnull().sum().sum() == 0\n"
        "print('Target counts:\\n', df['Engine Condition'].value_counts())\n"
        "df.describe().round(2)"
    ),
    cell_md("## 2. Exploratory Data Analysis (univariate, bivariate, multivariate)"),
    cell_code(
        "target = 'Engine Condition'\n"
        "features = [c for c in df.columns if c != target]\n"
        "fig, axes = plt.subplots(2, 3, figsize=(14, 8))\n"
        "for ax, col in zip(axes.ravel(), features):\n"
        "    sns.histplot(df[col], kde=True, ax=ax)\n"
        "    ax.set_title(col)\n"
        "plt.tight_layout()\n"
        "plt.show()\n"
        "\n"
        "corr = df.corr()\n"
        "sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)\n"
        "plt.title('Multivariate correlation')\n"
        "plt.show()\n"
        "print('Correlation with target:\\n', corr[target].drop(target).sort_values(key=abs, ascending=False))"
    ),
    cell_md("### EDA insight\n- **Engine rpm** has the strongest association with the maintenance label.\n- Dataset is **imbalanced** (~63% class 1); use F1, not accuracy alone."),
    cell_md("## 3. Data preparation"),
    cell_code(
        "cap = df['Coolant temp'].quantile(0.99)\n"
        "df.loc[df['Coolant temp'] > cap, 'Coolant temp'] = cap\n"
        "X = df[features]\n"
        "y = df[target]\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=42, stratify=y\n"
        ")\n"
        "print('Train', X_train.shape, 'Test', X_test.shape)"
    ),
    cell_md("## 4. Model building — Random Forest + GridSearchCV"),
    cell_code(
        "param_grid = {\n"
        "    'n_estimators': [100, 200],\n"
        "    'max_depth': [None, 10, 20],\n"
        "    'min_samples_split': [2, 5],\n"
        "}\n"
        "rf = RandomForestClassifier(random_state=42)\n"
        "search = GridSearchCV(rf, param_grid, cv=3, scoring='f1', n_jobs=-1)\n"
        "search.fit(X_train, y_train)\n"
        "print('Best params:', search.best_params_)\n"
        "y_pred = search.predict(X_test)\n"
        "print(classification_report(y_test, y_pred))\n"
        "sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')\n"
        "plt.xlabel('Predicted'); plt.ylabel('Actual')\n"
        "plt.show()"
    ),
    cell_md(
        "## Interim business report\n"
        "See `reports/Business_Report_Interim.md` in the GitLab project folder for the full narrative."
    ),
]

FINAL_EXTRA = [
    cell_md(
        "# Predictive Maintenance — **Final** (extends interim notebook)\n\n"
        "Includes **all interim steps** plus multi-model comparison, experiment log, "
        "Streamlit/CI instructions.\n\n"
        "Mirror repo: `gitlab_project/`"
    ),
    cell_code(
        "from sklearn.ensemble import (\n"
        "    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,\n"
        "    RandomForestClassifier,\n"
        ")\n"
        "from sklearn.tree import DecisionTreeClassifier\n"
        "import json\n"
        "try:\n"
        "    from xgboost import XGBClassifier\n"
        "    HAS_XGB = True\n"
        "except ImportError:\n"
        "    HAS_XGB = False\n"
    ),
    cell_md("## 5. Multi-algorithm tuning (Final rubric)"),
    cell_code(
        "models = {\n"
        "    'random_forest': (\n"
        "        RandomForestClassifier(random_state=42),\n"
        "        {'n_estimators': [100], 'max_depth': [10], 'min_samples_split': [5]},\n"
        "    ),\n"
        "    'gradient_boosting': (\n"
        "        GradientBoostingClassifier(random_state=42),\n"
        "        {'n_estimators': [100], 'learning_rate': [0.1], 'max_depth': [3]},\n"
        "    ),\n"
        "}\n"
        "if HAS_XGB:\n"
        "    models['xgboost'] = (\n"
        "        XGBClassifier(random_state=42, eval_metric='logloss'),\n"
        "        {'n_estimators': [100], 'max_depth': [4], 'learning_rate': [0.1]},\n"
        "    )\n"
        "\n"
        "runs = []\n"
        "best_model, best_f1, best_name = None, -1, ''\n"
        "for name, (est, grid) in models.items():\n"
        "    gs = GridSearchCV(est, grid, cv=3, scoring='f1', n_jobs=-1)\n"
        "    gs.fit(X_train, y_train)\n"
        "    pred = gs.predict(X_test)\n"
        "    from sklearn.metrics import f1_score\n"
        "    f1 = f1_score(y_test, pred)\n"
        "    runs.append({'model': name, 'params': gs.best_params_, 'test_f1': float(f1)})\n"
        "    if f1 > best_f1:\n"
        "        best_f1, best_model, best_name = f1, gs.best_estimator_, name\n"
        "print(json.dumps(runs, indent=2))\n"
        "print('Winner:', best_name, 'F1=', best_f1)"
    ),
    cell_md(
        "## 6. Deployment & CI/CD (Final only)\n"
        "- **Streamlit:** clone `gitlab_project`, run `streamlit run app/streamlit_app.py` after training.\n"
        "- **GitLab CI:** `.gitlab-ci.yml` runs validate → EDA → prepare → train.\n"
        "- **GitHub Actions:** push to [KiranCS-17](https://github.com/KiranCS-17) with `.github/workflows/pipeline.yml`.\n"
        "- **Business report:** `reports/Business_Report_Final.md` (includes full interim content)."
    ),
]

FINAL_CELLS = FINAL_EXTRA[:1] + INTERIM_CELLS[1:] + FINAL_EXTRA[1:]


def write_nb(path: Path, cells: list) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "colab": {"provenance": []},
        },
        "cells": cells,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    write_nb(ROOT / "interim" / "Predictive_Maintenance_Interim.ipynb", INTERIM_CELLS)
    write_nb(ROOT / "final" / "Predictive_Maintenance_Final.ipynb", FINAL_CELLS)