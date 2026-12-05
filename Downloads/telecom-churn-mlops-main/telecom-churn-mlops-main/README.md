# Telecom Customer Churn MLOps Pipeline

End-to-end MLOps workflow for predicting telecom customer churn (`set2_telecom_churn.csv`), built for local execution and GitHub CI/CD (`https://github.com/Adharshinivankayala`).

## Project Structure

- `data/set2_telecom_churn.csv` — Telecom customer churn dataset (`tenure_months`, `monthly_charges`, `support_calls`, `contract`, `internet`, `payment`, `churn`)
- `src/eda.py` — Exploratory Data Analysis (shape, dtypes, summary stats, missing/duplicate check, and visualizations)
- `src/preprocessing.py` — Cleaning, stratified splitting, and scikit-learn `ColumnTransformer` preprocessing
- `src/train.py` — Trains Logistic Regression & Random Forest models, computes metrics & confusion matrices, logs parameters/metrics/artifacts to MLflow, and compares runs
- `src/pipeline.py` — Four-component orchestration pipeline (`data_loading` → `preprocessing` → `training` → `evaluation`)
- `src/kfp_pipeline.py` — Kubeflow Pipelines v2 (`kfp.dsl`) component & DAG definition
- `tests/test_pipeline.py` — Automated `pytest` validation suite for preprocessing, training, performance gates, and FastAPI endpoints
- `.github/workflows/ml_pipeline.yml` — GitHub Actions CI/CD workflow (Ruff lint, Pytest, pipeline + model validation gate, Docker build check)
- `app/main.py` & `Dockerfile` — FastAPI service with interactive MLOps dashboard (`/`), Swagger UI (`/docs`), `/health`, `/metrics`, and `/predict`

## Quickstart

```bash
# 1. Run EDA
python -m src.eda

# 2. Run Orchestration Pipeline (includes EDA, preprocessing, MLflow tracking, evaluation)
python -m src.pipeline

# 3. Run Tests
pytest -v

# 4. Serve FastAPI Locally
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 5. Build & Run Docker Container
docker build -t telecom-churn-api .
docker run -d -p 8000:8000 --name telecom-churn-api telecom-churn-api
```
