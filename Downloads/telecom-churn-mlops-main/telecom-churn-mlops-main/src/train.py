"""Model training, evaluation, and MLflow experiment tracking."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor, load_data, prepare_train_test

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "set2_telecom_churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
EXPERIMENT_NAME = "telecom-churn-prediction"


def get_candidate_models(random_state: int = 42) -> dict[str, tuple[Any, dict[str, Any]]]:
    """Return candidate classification models and their logged hyperparameters."""
    return {
        "logistic_regression": (
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
            {
                "model_type": "LogisticRegression",
                "C": 1.0,
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": random_state,
            },
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=random_state,
            ),
            {
                "model_type": "RandomForestClassifier",
                "n_estimators": 200,
                "max_depth": 6,
                "min_samples_leaf": 3,
                "class_weight": "balanced",
                "random_state": random_state,
            },
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: Any, y_prob: Any) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(
    cm: list[list[int]], model_name: str, output_path: Path
) -> Path:
    """Render and save a confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def configure_mlflow(mlruns_dir: Path, experiment_name: str = EXPERIMENT_NAME) -> Any:
    """Configure MLflow SQLite backend and return the active experiment."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    db_path = (mlruns_dir / "mlflow.db").resolve()
    artifact_root = (mlruns_dir / "artifacts").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifact_root.as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    return mlflow.get_experiment_by_name(experiment_name)


def train_and_track(
    data_path: Path | str = DEFAULT_DATA_PATH,
    models_dir: Path | str = MODELS_DIR,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    mlruns_dir: Path | str = MLRUNS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train two models, log experiments to MLflow, compare runs, and persist best model."""
    models_dir = Path(models_dir)
    artifacts_dir = Path(artifacts_dir)
    plots_dir = artifacts_dir / "plots"
    mlruns_dir = Path(mlruns_dir)

    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    X_train, X_test, y_train, y_test = prepare_train_test(
        df, test_size=test_size, random_state=random_state
    )

    experiment = configure_mlflow(mlruns_dir, EXPERIMENT_NAME)

    run_summaries: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for model_key, (estimator, params) in get_candidate_models(random_state).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_key) as run:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(y_test, y_pred, y_prob)

            cm_plot_path = save_confusion_matrix_plot(
                metrics["confusion_matrix"],
                params["model_type"],
                plots_dir / f"confusion_matrix_{model_key}.png",
            )

            mlflow.log_params(
                {
                    **params,
                    "test_size": test_size,
                    "train_samples": len(X_train),
                    "test_samples": len(X_test),
                }
            )
            mlflow.log_metrics(
                {
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1_score"],
                    "roc_auc": metrics["roc_auc"],
                }
            )
            mlflow.log_artifact(str(cm_plot_path), artifact_path="plots")
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="cloudpickle",
                input_example=X_train.iloc[:2],
            )

            trained_pipelines[model_key] = pipeline
            run_summaries.append(
                {
                    "run_id": run.info.run_id,
                    "model_key": model_key,
                    "model_type": params["model_type"],
                    "params": params,
                    **metrics,
                    "confusion_matrix_plot": str(cm_plot_path),
                }
            )

    # Compare runs via MLflow search_runs
    runs_df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.f1_score DESC", "metrics.accuracy DESC"],
    )

    # Select best run among current candidates (by f1_score, then accuracy)
    best_summary = max(
        run_summaries,
        key=lambda r: (r["f1_score"], r["accuracy"], r["roc_auc"]),
    )
    best_model_key = best_summary["model_key"]
    best_pipeline = trained_pipelines[best_model_key]

    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)

    metadata = {
        "experiment_name": EXPERIMENT_NAME,
        "mlflow_tracking_uri": mlflow.get_tracking_uri(),
        "best_model_key": best_model_key,
        "best_model_type": best_summary["model_type"],
        "best_run_id": best_summary["run_id"],
        "best_metrics": {
            "accuracy": best_summary["accuracy"],
            "precision": best_summary["precision"],
            "recall": best_summary["recall"],
            "f1_score": best_summary["f1_score"],
            "roc_auc": best_summary["roc_auc"],
            "confusion_matrix": best_summary["confusion_matrix"],
        },
        "models_compared": run_summaries,
        "total_mlflow_runs_recorded": int(len(runs_df)),
        "model_artifact_path": str(best_model_path),
    }

    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with (artifacts_dir / "mlflow_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=== MLFLOW MODEL COMPARISON ===")
    for r in run_summaries:
        print(
            f"- {r['model_type']} (run_id={r['run_id'][:8]}): "
            f"accuracy={r['accuracy']:.4f}, precision={r['precision']:.4f}, "
            f"recall={r['recall']:.4f}, f1={r['f1_score']:.4f}, roc_auc={r['roc_auc']:.4f}, "
            f"cm={r['confusion_matrix']}"
        )
    print(
        f"\nSelected Best Model: {best_summary['model_type']} "
        f"(f1_score={best_summary['f1_score']:.4f}) -> saved to {best_model_path}"
    )
    return metadata


if __name__ == "__main__":
    train_and_track()
