# Business Report — Interim Submission  
## Predictive Maintenance for Engine Health (Great Learning Capstone)

**Author:** Kiran CS  
**GitHub profile:** [KiranCS-17](https://github.com/KiranCS-17)  
**Dataset:** `data/engine_data.csv` (19,535 records × 7 columns)  
**Deliverable type:** Interim report (40-point rubric)  
**Companion code:** `gitlab_project/` scripts · `google_colab/interim/` notebook  

---

## 1. Executive summary

Unplanned engine failures create repair costs, fleet downtime, and safety exposure. This interim project builds a **binary predictive maintenance classifier** that ingests six continuous sensor readings and predicts whether an engine should be flagged for maintenance (`Engine Condition = 1`) or treated as operating normally (`0`).

Interim scope completes **data registration**, **exploratory data analysis (EDA)**, **data preparation with workflow artifacts**, and **multi-algorithm model building with hyperparameter tuning and experiment logging**. A Random Forest–family model with grid search is the recommended baseline for the final phase (deployment + CI/CD).

---

## 2. Business context and problem statement

| Stakeholder | Pain point | Value from ML |
|-------------|------------|----------------|
| Fleet operators | Unscheduled stops, SLA breaches | Earlier work orders before failure |
| OEM / service network | Warranty cost, brand risk | Sensor-driven maintenance policies |
| Vehicle owners | Surprise repair bills | Actionable alerts from telematics |

**Objective:** Train a model that classifies engine health from historical sensor logs so maintenance can be scheduled **before** functional failure.

**Success criteria (interim):**

- Validated, versioned dataset under `data/`
- Documented EDA insights tied to sensor physics
- Reproducible train/test splits as pipeline artifacts
- Tuned models compared on **precision, recall, F1, accuracy**
- Business-ready narrative aligned with the interim rubric checklist

---

## 3. Data collection and description

Data represent operating parameters consistent with small and large combustion engines (vehicles, generators, compact machinery). Features:

| Variable | Business meaning | Unit (typical) |
|----------|------------------|----------------|
| Engine rpm | Rotational speed — load proxy | RPM |
| Lub oil pressure | Lubrication adequacy | bar / kPa |
| Fuel pressure | Combustion supply stability | bar / kPa |
| Coolant pressure | Cooling loop integrity | bar / kPa |
| lub oil temp | Oil viscosity / thermal stress | °C |
| Coolant temp | Overheating risk | °C |
| **Engine Condition** | **Target: 0 normal, 1 maintenance/fault flag** | Binary |

**Registration checks (see `scripts/validate_data.py`):**

- 19,535 rows, **no missing values**, **no duplicate rows**
- All six sensors numeric; target strictly `{0, 1}`
- Class distribution: **7,218 normal (36.9%)**, **12,317 maintenance (63.1%)** — moderate imbalance

---

## 4. Exploratory data analysis (rubric mapping)

### 4.1 Data overview

- RPM range: ~61–2,239 (wide spread → mixed engine types or operating modes)
- Pressures and temperatures are mostly plausible; **coolant temp** has a heavy upper tail (max ~195°C). Preparation caps values above the **99th percentile (~92°C)** so extreme telematics spikes do not dominate tree splits.

### 4.2 Univariate analysis

- RPM, pressures, and temperatures are **unimodal to mildly skewed**; no heavy tails except the single coolant outlier
- Maintenance class is **majority-positive (63%)** — accuracy alone can look optimistic while under-detecting normal engines

### 4.3 Bivariate analysis (feature vs target)

| Sensor | Mean when class 0 (normal) | Mean when class 1 (maintenance) | Interpretation |
|--------|----------------------------|---------------------------------|----------------|
| **Engine rpm** | **885.0** | **736.3** | Strongest separator — maintenance flag co-occurs with **lower RPM** (idle/light load or derating) |
| Fuel pressure | 6.24 | 6.90 | Slight increase under maintenance label |
| Lub oil pressure | 3.22 | 3.35 | Minor positive shift |
| Coolant / oil temps | ~78–79 | ~77–78 | Small negative shift |

**Pearson correlation with target (ranked by \|r\|):**

1. Engine rpm: **−0.27**
2. Fuel pressure: **+0.12**
3. lub oil temp: **−0.09**
4. Other sensors: \|r\| &lt; 0.07

### 4.4 Multivariate analysis

- Sensor-to-sensor correlations are **weak to moderate** (no redundant pair above ~0.5 in the full matrix) → tree ensembles are appropriate without aggressive dimensionality reduction
- RPM anti-correlates with maintenance label while fuel pressure mildly co-moves with maintenance — consistent with **mixed operating regimes** rather than a single failure mode

### 4.5 EDA insights / observations

1. **RPM is the primary explanatory signal** for this labeled dataset; dashboards should prioritize RPM trend alerts.
2. **Class imbalance** favors maintenance; optimize **F1 and recall on class 0** if “missed normal” is costly, or emphasize **recall on class 1** if missing faults is unacceptable (fleet policy choice).
3. Temperature and pressure features provide **incremental lift** but are noisy alone — multivariate models are required.
4. One extreme coolant reading suggests **telemetry QA rules** (range checks) in production, not only ML.

*Figures:* run `python scripts/run_eda.py` → `artifacts/eda/*.png`

---

## 5. Data preparation

**Steps (`scripts/prepare_data.py`):**

1. Load from `data/engine_data.csv` (repository path — rubric requirement)
2. Drop duplicates (0 found)
3. Cap extreme coolant temperature at 99th percentile
4. **Stratified 80/20 split** (`random_state=42`) preserving ~63% maintenance rate in train and test
5. Persist **`artifacts/train.csv`** and **`artifacts/test.csv`** as **workflow artifacts** for training jobs / CI

**Train:** 15,628 rows · **Test:** 3,907 rows  

No identifier columns were removed (none present). All six sensors retained as features.

---

## 6. Model building, algorithms, and strategy

### 6.1 Why ensemble tree models?

- **Non-linear boundaries** between RPM bands and maintenance state
- **Low feature dimensionality** (6) — deep learning not required at interim
- **Interpretability** via feature importance (Random Forest / boosting)

### 6.2 Algorithms evaluated (rubric list)

| Algorithm | Role in pipeline |
|-----------|------------------|
| Decision Tree | Interpretable baseline, high variance |
| Bagging | Variance reduction over trees |
| **Random Forest** | Strong default, handles interactions |
| AdaBoost | Sequential emphasis on hard examples |
| Gradient Boosting | High accuracy boosting |
| XGBoost | Regularized boosting (if dependency installed) |

### 6.3 Training protocol

- **Input:** workflow artifacts `train.csv` / `test.csv`
- **Tuning:** `GridSearchCV`, 3-fold CV, **scoring = F1** (balances precision/recall under imbalance)
- **Logging:** all parameter grids and test metrics → `artifacts/experiment_log.json`
- **Selection rule:** highest **test F1**; tie-break on recall for class 1 (maintenance)

### 6.4 Interim benchmark results (local pipeline run)

Best model across rubric algorithms (**AdaBoost**):

- **Best params:** `learning_rate=0.05`, `n_estimators=50`
- **Test accuracy:** 0.66
- **Test F1 (maintenance class):** 0.77
- **Precision (class 1):** 0.68 · **Recall (class 1):** 0.89

Other families (same split): Random Forest F1 ≈ 0.76, Gradient Boosting F1 ≈ 0.76, XGBoost F1 ≈ 0.76 — see `artifacts/experiment_log.json`.

**Confusion matrix interpretation:**

- Model **catches most maintenance cases** (high recall on class 1) but **false alarms on normal engines** remain (class 0 recall ~0.35). For fleet ops, pair with **threshold tuning** or **cost-sensitive learning** in the final phase.

**Persistence:** `models/best_model.joblib`

---

## 7. Interim limitations (addressed in final report)

- No real-time Streamlit deployment yet
- No GitLab/GitHub automated pipeline in interim submission path (scripts ready locally)
- Label definition in coursework text vs empirical RPM pattern should be **validated with domain SMEs**

---

## 8. Interim business report checklist (self-audit)

| Rubric item | Status |
|-------------|--------|
| Master folder + `data/` + CSV | Done |
| Validation script + summary | `validate_data.py` |
| EDA: univariate / bivariate / multivariate + insights | Done + figures |
| Load from repo, clean, split, save artifacts | `prepare_data.py` |
| Tune ≥1 rubric algorithms, log params, evaluate, save model | `train_model.py` |
| Professional business narrative | This document |

---

## 9. References

- Course problem statement: `predictive_maintainence.docx`
- Scikit-learn model selection: [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/)
- Repository template: `gitlab_project/`