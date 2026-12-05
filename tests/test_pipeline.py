"""Automated tests for preprocessing, model training, pipeline, and FastAPI serving."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.pipeline import run_pipeline
from src.preprocessing import (
    FEATURE_COLUMNS,
    build_preprocessor,
    clean_data,
    load_data,
    prepare_train_test,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "set2_telecom_churn.csv"


def test_load_data_and_schema() -> None:
    df = load_data(DATA_PATH)
    assert len(df) > 0
    for col in FEATURE_COLUMNS + ["churn"]:
        assert col in df.columns


def test_clean_data_removes_duplicates_and_normalizes() -> None:
    sample = pd.DataFrame(
        [
            {
                "tenure_months": 10,
                "monthly_charges": 55.0,
                "support_calls": 1,
                "contract": " Monthly ",
                "internet": "Fiber",
                "payment": "Check",
                "churn": " Yes ",
            },
            {
                "tenure_months": 10,
                "monthly_charges": 55.0,
                "support_calls": 1,
                "contract": " Monthly ",
                "internet": "Fiber",
                "payment": "Check",
                "churn": " Yes ",
            },
            {
                "tenure_months": 40,
                "monthly_charges": 70.0,
                "support_calls": 0,
                "contract": "two_year",
                "internet": "dsl",
                "payment": "card",
                "churn": "no",
            },
        ]
    )
    cleaned = clean_data(sample)
    assert len(cleaned) == 2
    assert set(cleaned["churn"]) == {"yes", "no"}
    assert cleaned.loc[0, "contract"] == "monthly"


def test_preprocessor_and_split() -> None:
    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = prepare_train_test(df, test_size=0.2, random_state=42)
    assert len(X_train) > len(X_test)
    assert abs(y_train.mean() - y_test.mean()) < 0.03

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    assert X_train_t.shape[0] == len(X_train)
    assert X_test_t.shape[0] == len(X_test)
    assert X_train_t.shape[1] == X_test_t.shape[1]


def test_end_to_end_pipeline_and_model_performance(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    models_dir = tmp_path / "models"
    mlruns_dir = tmp_path / "mlruns"

    summary = run_pipeline(
        data_path=DATA_PATH,
        artifacts_dir=artifacts_dir,
        models_dir=models_dir,
        mlruns_dir=mlruns_dir,
    )
    assert summary["status"] == "SUCCEEDED"
    assert len(summary["components"]) == 4
    assert (models_dir / "best_model.joblib").exists()

    with (models_dir / "model_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert len(metadata["models_compared"]) == 2
    best_metrics = metadata["best_metrics"]
    assert best_metrics["accuracy"] >= 0.65
    assert best_metrics["roc_auc"] >= 0.65


def test_fastapi_endpoints() -> None:
    if not (PROJECT_ROOT / "models" / "best_model.joblib").exists():
        pytest.skip("Trained model artifact not present yet.")

    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "healthy"
    assert health_res.json()["model_loaded"] is True

    dash_res = client.get("/")
    assert dash_res.status_code == 200
    assert "Telecom Customer Churn MLOps Platform" in dash_res.text

    pred_res = client.post(
        "/predict",
        json={
            "tenure_months": 3,
            "monthly_charges": 95.5,
            "support_calls": 4,
            "contract": "monthly",
            "internet": "fiber",
            "payment": "check",
        },
    )
    assert pred_res.status_code == 200
    body = pred_res.json()
    assert body["churn_prediction"] in {"yes", "no"}
    assert 0.0 <= body["churn_probability"] <= 1.0

    bad_res = client.post(
        "/predict",
        json={
            "tenure_months": -5,
            "monthly_charges": 50.0,
            "support_calls": 1,
            "contract": "invalid_contract",
            "internet": "fiber",
            "payment": "card",
        },
    )
    assert bad_res.status_code == 422
