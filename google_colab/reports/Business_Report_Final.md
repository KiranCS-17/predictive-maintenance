# Business Report — Final Submission  
## Predictive Maintenance for Engine Health (Great Learning Capstone)

**Author:** Kiran CS  
**GitHub:** [KiranCS-17](https://github.com/KiranCS-17)  
**Google Colab:** `google_colab/final/Predictive_Maintenance_Final.ipynb`  
**GitLab / GitHub repo:** `gitlab_project/` (`.gitlab-ci.yml` + `.github/workflows/pipeline.yml`)  

**Document structure:** This final report **includes the full interim business analysis** (Sections 1–9 below are carried forward and extended). Read Section 10 onward for final-only deliverables.

---

# PART A — Interim content (complete, unchanged scope)

## 1. Executive summary

Unplanned engine failures create repair costs, fleet downtime, and safety exposure. This project delivers a **binary predictive maintenance classifier** using six sensor features to flag maintenance need (`Engine Condition = 1`) vs normal operation (`0`).

Interim foundations — registration, EDA, preparation artifacts, tuned multi-algorithm models — are **productionized** in the final phase via **Streamlit deployment**, **GitLab CI**, **GitHub Actions**, and **actionable business recommendations**.

---

## 2. Business context and problem statement

| Stakeholder | Pain point | Value from ML |
|-------------|------------|----------------|
| Fleet operators | Unscheduled stops | Predictive work orders |
| OEM / dealers | Warranty exposure | Data-driven service packages |
| Drivers / owners | Safety + cost shock | Early warnings |

**Objective:** Classify engine health from sensor logs and enable **proactive maintenance scheduling**.

---

## 3. Data collection and description

- **File:** `data/engine_data.csv`
- **Volume:** 19,535 × 7 (6 sensors + binary target)
- **Quality:** no nulls, no duplicates at registration
- **Target balance:** 63.1% maintenance-positive — stratified splits mandatory

*(Full variable dictionary — see Interim Section 3 in `Business_Report_Interim.md` or above tables in notebook.)*

---

## 4. Exploratory data analysis — key findings

1. **Engine rpm** (r ≈ −0.27 with target) is the dominant signal; maintenance-labeled units trend **lower RPM**.
2. **Fuel pressure** shows mild positive association with maintenance flag.
3. **Temperature and coolant pressure** effects are small but useful in ensembles.
4. **One coolant outlier** → implement **sensor range validation** in ingestion layer.
5. Multivariate correlations among sensors are moderate → tree ensembles preferred.

EDA artifacts: `artifacts/eda/univariate_histograms.png`, `bivariate_boxplots.png`, `multivariate_correlation.png`

---

## 5. Data preparation

- Repository-relative load from `data/`
- Cleaning: duplicate removal, coolant cap at P99
- **80/20 stratified split** → `artifacts/train.csv`, `artifacts/test.csv`
- Artifacts consumed by `train_model.py`, CI jobs, and Colab final notebook

---

## 6. Model building and evaluation

**Algorithms:** Decision Tree, Bagging, Random Forest, AdaBoost, Gradient Boosting, XGBoost  

**Strategy:**

- Optimize **F1** under class imbalance
- Log every grid search in `artifacts/experiment_log.json`
- Ship **`models/best_model.joblib`** for deployment

**Production model (pipeline winner — AdaBoost):**

- Test F1 ≈ **0.77** on maintenance class with recall ≈ **0.89**
- Full comparison logged in `artifacts/experiment_log.json`
- Trade-off: normal-class recall ≈ 0.35 → use **threshold adjustment** or **two-stage rules** (RPM sanity checks + model score) in operations

---

## 7–9. Interim limitations, checklist, references

See `Business_Report_Interim.md` Sections 7–9 for the interim self-audit and references. All interim rubric items are satisfied in code before final extensions.

---

# PART B — Final report extensions (60-point rubric)

## 10. Model deployment (Streamlit)

**Artifact:** `app/streamlit_app.py`  
**Dependencies:** `requirements.txt` (includes `streamlit`, `scikit-learn`, `joblib`, etc.)

**Behavior:**

1. Loads committed `models/best_model.joblib`
2. Collects six sensor inputs via web form
3. Returns class label + probability (if `predict_proba` available)
4. Suitable for **Streamlit Community Cloud** (set main file path to `app/streamlit_app.py`)

**Deployment checklist:**

| Step | Action |
|------|--------|
| 1 | Push repo with trained `models/best_model.joblib` |
| 2 | Create Streamlit Cloud app from GitHub `KiranCS-17` repo |
| 3 | Capture screenshot for final submission |
| 4 | Share public app URL in cover email / LMS |

---

## 11. Automated workflow (GitLab + GitHub)

### 11.1 GitLab CI (`.gitlab-ci.yml`)

| Stage | Job | Output |
|-------|-----|--------|
| register | `validate_data.py` | Pass/fail + logged summary |
| eda | `run_eda.py` | `artifacts/eda/` |
| prepare | `prepare_data.py` | `train.csv`, `test.csv` |
| train | `train_model.py` | `best_model.joblib`, `experiment_log.json` |
| deploy | smoke test | Confirms model exists before Streamlit release |

### 11.2 GitHub Actions (`.github/workflows/pipeline.yml`)

Mirrors the same steps for the **Final rubric GitHub automation**:

- Triggers on `push` to `main` / `manual dispatch`
- Uploads artifacts between jobs
- Optional commit of trained model back to `main` (enable `GITHUB_TOKEN` write permission)

**Submission evidence:**

- Link to GitHub repo under [KiranCS-17](https://github.com/KiranCS-17)
- Screenshot: repository tree (`data/`, `scripts/`, `app/`, `.github/workflows/`)
- Screenshot: green workflow run

---

## 12. Output evaluation (what reviewers should see)

| Deliverable | Location |
|-------------|----------|
| Repo structure | `gitlab_project/` root |
| Dataset | `data/engine_data.csv` |
| CI definition | `.gitlab-ci.yml`, `.github/workflows/pipeline.yml` |
| Streamlit app | `app/streamlit_app.py` + Cloud URL |
| Experiment trace | `artifacts/experiment_log.json` |
| EDA figures | `artifacts/eda/` |
| Colab notebooks | `google_colab/interim/`, `google_colab/final/` |

---

## 13. Actionable insights and recommendations

### 13.1 Key takeaways for the business

1. **RPM monitoring is the highest ROI sensor** for this labeled dataset — invest in calibration and sampling frequency on telematics RPM before adding exotic sensors.
2. The trained classifier is **sensitive to maintenance flags** (high recall on class 1) — suitable for **“inspect within 48h”** workflows, not for **“ground the vehicle immediately”** without human confirmation.
3. **63% positive prevalence** in history may reflect fleet policy (aggressive maintenance labeling) not true failure rate — recalibrate thresholds on **fresh holdout data** from production.
4. Combine **ML score + rule engine**: e.g., alert if `model=1` **and** `Coolant temp > 90°C` to reduce false positives.

### 13.2 Recommended operating playbook

| Priority | Action | Owner |
|----------|--------|--------|
| P0 | Deploy Streamlit / API scoring on live feeds | Data + DevOps |
| P1 | Weekly retrain with new labeled work orders | Data Science |
| P1 | Define cost matrix (FN vs FP) with fleet PMO | Business |
| P2 | Add SHAP/feature importance to work order UI | Data Science |
| P2 | Integrate CI retraining on labeled month-close | MLOps |

### 13.3 Model risk and governance

- Document **label provenance** (who set `Engine Condition` and when)
- Version datasets via DVC or Git LFS if size grows
- Log predictions for drift detection (RPM distribution shift)

---

## 14. Google Colab alignment

| Notebook | Covers |
|----------|--------|
| `google_colab/interim/Predictive_Maintenance_Interim.ipynb` | Registration → EDA → prep → single-model tuning (Interim) |
| `google_colab/final/Predictive_Maintenance_Final.ipynb` | Full interim + multi-model comparison + deployment notes + CI mapping (Final) |

Upload `google_colab/data/engine_data.csv` or mount Drive; mirror paths to match Git repo layout for consistency.

---

## 15. Final business report checklist (self-audit)

| Final rubric section | Points (ref) | Evidence |
|----------------------|--------------|----------|
| Data registration | 2 | `validate_data.py`, `data/` |
| EDA | 3 | Notebook + `run_eda.py` |
| Data preparation | 4 | `prepare_data.py`, artifacts |
| Model + tracking | 6 | `train_model.py`, `experiment_log.json` |
| Streamlit deployment | 12 | `app/streamlit_app.py`, Cloud URL |
| GitHub Actions workflow | 15 | `pipeline.yml`, push automation |
| Output evaluation | 8 | Links + screenshots |
| Actionable insights | 4 | Section 13 |
| Report quality | 6 | This document + interim |

---

## 16. Conclusion

The predictive maintenance solution progresses from **analytic proof (interim)** to **operational MVP (final)**: reproducible data contracts, ensemble models with logged experiments, CI/CD on GitLab/GitHub, and a Streamlit interface for stakeholders. Next evolution: live ingestion, threshold optimization from business costs, and periodic retraining governed by fleet reliability KPIs.

---

*End of Final Business Report*