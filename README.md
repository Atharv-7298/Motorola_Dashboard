
# Experiment 8 — Dashboard, Responsible AI & Final Portfolio

This repository contains:
- **Streamlit Dashboard** (`app.py`) with metrics, SHAP, and drift checks (Evidently)
- **Prediction API** (`api.py`, FastAPI)
- **Responsible AI Report** (`Responsible_AI.md`)
- **GitHub Actions** workflow for CI
- Optional `featureeng.csv` for local testing

## Quickstart
```bash
pip install -r requirements.txt
# Run dashboard
streamlit run app.py
# Run API
uvicorn api:app --host 0.0.0.0 --port 8000
```

## Expected Project Structure
```
.
├── app.py
├── api.py
├── featureeng.csv              # optional local data
├── models/
│   └── model.pkl               # saved after first app run
├── Responsible_AI.md
├── requirements.txt
├── .github/workflows/ci.yml
└── README.md
```

## Deploy
- **Streamlit Community Cloud:** Connect this repo and choose `app.py` as the entry point.
- **Render/Heroku for API:** Deploy `api.py` via `uvicorn`.

## Notes
- The dashboard can train a baseline if you haven't saved a model yet.
- SHAP visualizations are optimized for tree-based models (RandomForest).
- Evidently report compares train vs test by default; upload your real baseline/current data for production drift.
