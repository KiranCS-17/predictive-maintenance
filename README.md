# Predictive Maintenance Capstone

Great Learning assignment based on `predictive_maintainence.docx` and `engine_data.csv`.

## Project split

| Folder | Purpose |
|--------|---------|
| [`google_colab/`](google_colab/) | Interim + Final **Colab notebooks**, data, business reports |
| [`gitlab_project/`](gitlab_project/) | **GitLab / GitHub** repo: scripts, CI, Streamlit, reports |

## Reports

- **Interim:** `gitlab_project/reports/Business_Report_Interim.md` (or Colab copy)
- **Final:** `gitlab_project/reports/Business_Report_Final.md` — includes **all interim content** plus deployment, CI, recommendations

## Quick start (GitLab project)

```powershell
cd gitlab_project
pip install -r requirements.txt
python scripts/validate_data.py
python scripts/run_eda.py
python scripts/prepare_data.py
python scripts/train_model.py
streamlit run app/streamlit_app.py
```

GitHub: [KiranCS-17](https://github.com/KiranCS-17) — push `gitlab_project/` and enable Actions + Streamlit Cloud.