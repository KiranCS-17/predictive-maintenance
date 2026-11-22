# Google Colab — Predictive Maintenance Project

Two submission tracks aligned with the course **interim (40 pts)** and **final (60 pts)** rubrics.

| Folder | Artifact | Rubric |
|--------|-----------|--------|
| `interim/` | `Predictive_Maintenance_Interim.ipynb` | Registration, EDA, prep, tuned model, interim business report |
| `final/` | `Predictive_Maintenance_Final.ipynb` | **All interim content** + multi-model compare, deployment/CI notes |
| `data/` | `engine_data.csv` | Upload or mount alongside notebook |
| `reports/` | Copies of business reports | Link to `../gitlab_project/reports/` |

## How to run in Colab

1. Zip `google_colab/` or upload `data/engine_data.csv` when prompted in the notebook.
2. Open `interim/Predictive_Maintenance_Interim.ipynb` for the first milestone.
3. Open `final/Predictive_Maintenance_Final.ipynb` for the complete capstone (extends interim cells).

## GitLab / GitHub twin project

Operational repo with scripts, Streamlit, and CI:  
`../gitlab_project/`

GitHub profile: [KiranCS-17](https://github.com/KiranCS-17)

## Regenerate notebooks locally

```bash
python google_colab/build_notebooks.py
```