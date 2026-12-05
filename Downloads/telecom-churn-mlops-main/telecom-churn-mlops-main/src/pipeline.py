"""Orchestration pipeline with modular components for Telecom Churn MLOps."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.pipeline import Pipeline

from src.eda import run_eda
from src.preprocessing import (
    build_preprocessor,
    clean_data,
    load_data,
    prepare_train_test,
)
from src.train import (
    EXPERIMENT_NAME,
    configure_mlflow,
    evaluate_predictions,
    get_candidate_models,
    save_confusion_matrix_plot,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ComponentResult:
    """Output wrapper for an orchestration pipeline component."""

    name: str
    status: str
    duration_seconds: float
    outputs: dict[str, Any]


def data_loading_component(
    data_path: Path | str, work_dir: Path
) -> ComponentResult:
    """Component 1: Load raw CSV data, run EDA, and persist validated raw snapshot."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(data_path)
    eda_report = run_eda(data_path=data_path, artifacts_dir=work_dir.parent)

    raw_snapshot_path = work_dir / "raw_data.parquet"
    try:
        df.to_parquet(raw_snapshot_path, index=False)
    except Exception:
        raw_snapshot_path = work_dir / "raw_data.csv"
        df.to_csv(raw_snapshot_path, index=False)

    duration = round(time.perf_counter() - t0, 4)
    return ComponentResult(
        name="data_loading",
        status="SUCCEEDED",
        duration_seconds=duration,
        outputs={
            "raw_data_path": str(raw_snapshot_path),
            "row_count": int(len(df)),
            "column_count": int(df.shape[1]),
            "duplicate_records": eda_report["duplicate_records"],
            "total_missing": eda_report["total_missing"],
        },
    )


def preprocessing_component(
    raw_data_path: Path | str,
    work_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ComponentResult:
    """Component 2: Clean data, encode target, and create stratified train/test datasets."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    path = Path(raw_data_path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    cleaned = clean_data(df)
    X_train, X_test, y_train, y_test = prepare_train_test(
        cleaned, test_size=test_size, random_state=random_state
    )

    train_df = X_train.copy()
    train_df["churn"] = y_train.values
    test_df = X_test.copy()
    test_df["churn"] = y_test.values

    train_path = work_dir / "train_split.csv"
    test_path = work_dir / "test_split.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    duration = round(time.perf_counter() - t0, 4)
    return ComponentResult(
        name="preprocessing",
        status="SUCCEEDED",
        duration_seconds=duration,
        outputs={
            "train_path": str(train_path),
            "test_path": str(test_path),
            "cleaned_rows": int(len(cleaned)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        },
    )


def training_component(
    train_path: Path | str,
    work_dir: Path,
    mlruns_dir: Path,
    random_state: int = 42,
) -> ComponentResult:
    """Component 3: Train candidate classification models and log runs to MLflow."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    mlruns_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=["churn"])
    y_train = train_df["churn"].astype(int)

    configure_mlflow(mlruns_dir, EXPERIMENT_NAME)

    trained_artifacts: dict[str, dict[str, Any]] = {}
    for model_key, (estimator, params) in get_candidate_models(random_state).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        with mlflow.start_run(run_name=f"pipeline_{model_key}") as run:
            pipeline.fit(X_train, y_train)
            mlflow.log_params({**params, "train_rows": len(X_train), "pipeline_stage": "training"})
            model_file = work_dir / f"{model_key}.joblib"
            joblib.dump(pipeline, model_file)
            trained_artifacts[model_key] = {
                "run_id": run.info.run_id,
                "model_type": params["model_type"],
                "params": params,
                "model_file": str(model_file),
            }

    duration = round(time.perf_counter() - t0, 4)
    return ComponentResult(
        name="training",
        status="SUCCEEDED",
        duration_seconds=duration,
        outputs={"trained_models": trained_artifacts},
    )


def evaluation_component(
    test_path: Path | str,
    trained_models: dict[str, dict[str, Any]],
    models_dir: Path,
    artifacts_dir: Path,
    mlruns_dir: Path,
) -> ComponentResult:
    """Component 4: Evaluate trained models, log metrics/artifacts to MLflow, and select best."""
    t0 = time.perf_counter()
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = artifacts_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=["churn"])
    y_test = test_df["churn"].astype(int)

    experiment = configure_mlflow(mlruns_dir, EXPERIMENT_NAME)

    eval_results: list[dict[str, Any]] = []
    for model_key, info in trained_models.items():
        pipeline = joblib.load(info["model_file"])
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_pred, y_prob)

        cm_plot = save_confusion_matrix_plot(
            metrics["confusion_matrix"],
            info["model_type"],
            plots_dir / f"confusion_matrix_{model_key}.png",
        )

        with mlflow.start_run(run_id=info["run_id"]):
            mlflow.log_metrics(
                {
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "roc_auc": metrics["roc_auc"],
                }
            )
            mlflow.log_artifact(str(cm_plot), artifact_path="plots")
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="cloudpickle",
                input_example=X_test.iloc[:2],
            )

        eval_results.append(
            {
                "run_id": info["run_id"],
                "model_key": model_key,
                "model_type": info["model_type"],
                "params": info["params"],
                "model_file": info["model_file"],
                **metrics,
                "confusion_matrix_plot": str(cm_plot),
            }
        )

    best = max(eval_results, key=lambda r: (r["f1_score"], r["accuracy"], r["roc_auc"]))
    best_pipeline = joblib.load(best["model_file"])
    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)

    runs_df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1_score DESC"],
    )

    metadata = {
        "experiment_name": EXPERIMENT_NAME,
        "mlflow_tracking_uri": mlflow.get_tracking_uri(),
        "best_model_key": best["model_key"],
        "best_model_type": best["model_type"],
        "best_run_id": best["run_id"],
        "best_metrics": {
            "accuracy": best["accuracy"],
            "precision": best["precision"],
            "recall": best["recall"],
            "f1_score": best["f1_score"],
            "roc_auc": best["roc_auc"],
            "confusion_matrix": best["confusion_matrix"],
        },
        "models_compared": eval_results,
        "total_mlflow_runs_recorded": int(len(runs_df)),
        "model_artifact_path": str(best_model_path),
    }

    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with (artifacts_dir / "mlflow_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    duration = round(time.perf_counter() - t0, 4)
    return ComponentResult(
        name="evaluation",
        status="SUCCEEDED",
        duration_seconds=duration,
        outputs={
            "best_model_key": best["model_key"],
            "best_model_type": best["model_type"],
            "best_metrics": metadata["best_metrics"],
            "best_model_path": str(best_model_path),
        },
    )


def run_pipeline(
    data_path: Path | str = PROJECT_ROOT / "data" / "set2_telecom_churn.csv",
    artifacts_dir: Path | str = PROJECT_ROOT / "artifacts",
    models_dir: Path | str = PROJECT_ROOT / "models",
    mlruns_dir: Path | str = PROJECT_ROOT / "mlruns",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the 4-component orchestration pipeline end-to-end."""
    artifacts_dir = Path(artifacts_dir)
    models_dir = Path(models_dir)
    mlruns_dir = Path(mlruns_dir)
    work_dir = artifacts_dir / "pipeline_work"

    pipeline_start = time.perf_counter()

    step1 = data_loading_component(data_path=data_path, work_dir=work_dir)
    step2 = preprocessing_component(
        raw_data_path=step1.outputs["raw_data_path"],
        work_dir=work_dir,
        test_size=test_size,
        random_state=random_state,
    )
    step3 = training_component(
        train_path=step2.outputs["train_path"],
        work_dir=work_dir,
        mlruns_dir=mlruns_dir,
        random_state=random_state,
    )
    step4 = evaluation_component(
        test_path=step2.outputs["test_path"],
        trained_models=step3.outputs["trained_models"],
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
        mlruns_dir=mlruns_dir,
    )

    total_duration = round(time.perf_counter() - pipeline_start, 4)
    summary = {
        "pipeline_name": "telecom-churn-mlops-pipeline",
        "orchestrator": "Local DAG Orchestrator (KFP-compatible components)",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SUCCEEDED",
        "total_duration_seconds": total_duration,
        "components": [
            {
                "name": step.name,
                "status": step.status,
                "duration_seconds": step.duration_seconds,
                "outputs": step.outputs,
            }
            for step in (step1, step2, step3, step4)
        ],
    }

    summary_path = artifacts_dir / "pipeline_run.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PIPELINE EXECUTION SUMMARY ===")
    for comp in summary["components"]:
        print(f"  [OK] {comp['name']:15s} ({comp['duration_seconds']:.3f}s)")
    print(f"Total pipeline duration: {total_duration:.3f}s -> saved to {summary_path}")
    return summary


if __name__ == "__main__":
    run_pipeline()
