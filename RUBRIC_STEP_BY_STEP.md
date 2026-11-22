# Rubric Step-by-Step Guide (Interim vs Final)

Reference: `predictive_maintainence.docx` evaluation tables.

## Interim report (40 points)

| Rubric section | Points | What to submit | Where in repo |
|----------------|--------|----------------|---------------|
| Data registration | 6 | `data/engine_data.csv` + validation script output | `gitlab_project/data/`, `scripts/validate_data.py` |
| EDA | 10 | Univariate, bivariate, multivariate + written insights | `scripts/run_eda.py`, notebook sections, `artifacts/eda/`, **Business_Report_Interim.md** |
| Data preparation | 10 | Clean, split, save train/test artifacts | `scripts/prepare_data.py` → `artifacts/train.csv`, `test.csv` |
| Model + tracking | 8 | Tune, log params, metrics, save model | `scripts/train_model.py` → `experiment_log.json`, `models/best_model.joblib` |
| Business report | 6 | Checklist-aligned narrative | `reports/Business_Report_Interim.md` |

**Colab:** run `google_colab/interim/Predictive_Maintenance_Interim.ipynb` and attach the interim business report.

---

## Final report (60 points)

Final = **all interim requirements** (reweighted) **plus** deployment, automation, outputs, and recommendations.

| Rubric section | Points | Extension beyond interim |
|----------------|--------|---------------------------|
| Data registration | 2 | Same scripts; CI runs validation on push |
| EDA | 3 | Same + archived figures from CI |
| Data preparation | 4 | Artifacts passed between CI jobs |
| Model + tracking | 6 | Full multi-algorithm log in JSON |
| **Model deployment** | **12** | **`app/streamlit_app.py`** + Streamlit Community Cloud |
| **GitHub Actions** | **15** | **`.github/workflows/pipeline.yml`** |
| **Output evaluation** | **8** | Repo link, workflow screenshot, Streamlit URL |
| **Actionable insights** | **4** | **Business_Report_Final.md** §13 |
| Business report | 6 | **Business_Report_Final.md** (Part A = interim, Part B = final) |

**GitLab:** push `gitlab_project/` and use `.gitlab-ci.yml` (parallel to GitHub for coursework).

**GitHub:** push to [KiranCS-17](https://github.com/KiranCS-17) and enable Actions.

**Colab:** `google_colab/final/Predictive_Maintenance_Final.ipynb` (interim cells + final extensions).

---

## Suggested submission order

1. **Interim:** Colab interim notebook + `Business_Report_Interim.md` + optional GitLab push through `train` stage.
2. **Final:** Complete GitHub workflow green run, deploy Streamlit, submit `Business_Report_Final.md` + screenshots + Colab final notebook.