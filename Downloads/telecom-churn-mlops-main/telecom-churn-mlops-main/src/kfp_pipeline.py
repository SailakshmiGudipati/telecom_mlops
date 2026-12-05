"""Kubeflow Pipelines (KFP v2) DAG specification for Telecom Churn MLOps.

Compiles the four-component workflow (data_loading -> preprocessing -> training -> evaluation)
into a Kubeflow Pipelines YAML specification (`artifacts/telecom_churn_kfp_pipeline.yaml`)
when the `kfp` SDK is installed.
"""

from __future__ import annotations

from pathlib import Path

try:
    from kfp import compiler, dsl
    from kfp.dsl import Dataset, Input, Metrics, Model, Output

    KFP_AVAILABLE = True
except ImportError:  # pragma: no cover
    KFP_AVAILABLE = False


if KFP_AVAILABLE:

    @dsl.component(
        base_image="python:3.11-slim",
        packages_to_install=["pandas==2.2.3", "scikit-learn==1.6.1"],
    )
    def data_loading_op(csv_path: str, raw_dataset: Output[Dataset]) -> None:
        import pandas as pd

        df = pd.read_csv(csv_path)
        df.to_csv(raw_dataset.path, index=False)

    @dsl.component(
        base_image="python:3.11-slim",
        packages_to_install=["pandas==2.2.3", "scikit-learn==1.6.1"],
    )
    def preprocessing_op(
        raw_dataset: Input[Dataset],
        train_dataset: Output[Dataset],
        test_dataset: Output[Dataset],
        test_size: float = 0.2,
    ) -> None:
        import pandas as pd
        from sklearn.model_selection import train_test_split

        df = pd.read_csv(raw_dataset.path).drop_duplicates().reset_index(drop=True)
        df["churn"] = df["churn"].str.strip().str.lower().map({"no": 0, "yes": 1})
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=42, stratify=df["churn"]
        )
        train_df.to_csv(train_dataset.path, index=False)
        test_df.to_csv(test_dataset.path, index=False)

    @dsl.component(
        base_image="python:3.11-slim",
        packages_to_install=["pandas==2.2.3", "scikit-learn==1.6.1", "joblib==1.4.2"],
    )
    def training_op(
        train_dataset: Input[Dataset],
        lr_model: Output[Model],
        rf_model: Output[Model],
    ) -> None:
        import joblib
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        train_df = pd.read_csv(train_dataset.path)
        X_train = train_df.drop(columns=["churn"])
        y_train = train_df["churn"]

        num_cols = ["tenure_months", "monthly_charges", "support_calls"]
        cat_cols = ["contract", "internet", "payment"]

        def make_preprocessor():
            return ColumnTransformer(
                [
                    (
                        "num",
                        Pipeline(
                            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
                        ),
                        num_cols,
                    ),
                    (
                        "cat",
                        Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="most_frequent")),
                                (
                                    "ohe",
                                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                ),
                            ]
                        ),
                        cat_cols,
                    ),
                ]
            )

        lr_pipe = Pipeline(
            [
                ("preprocessor", make_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
                ),
            ]
        )
        lr_pipe.fit(X_train, y_train)
        joblib.dump(lr_pipe, lr_model.path)

        rf_pipe = Pipeline(
            [
                ("preprocessor", make_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200, max_depth=6, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        )
        rf_pipe.fit(X_train, y_train)
        joblib.dump(rf_pipe, rf_model.path)

    @dsl.component(
        base_image="python:3.11-slim",
        packages_to_install=["pandas==2.2.3", "scikit-learn==1.6.1", "joblib==1.4.2"],
    )
    def evaluation_op(
        test_dataset: Input[Dataset],
        lr_model: Input[Model],
        rf_model: Input[Model],
        eval_metrics: Output[Metrics],
    ) -> str:
        import joblib
        import pandas as pd
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        test_df = pd.read_csv(test_dataset.path)
        X_test = test_df.drop(columns=["churn"])
        y_test = test_df["churn"]

        best_name = "logistic_regression"
        best_f1 = -1.0
        for name, model_input in [("logistic_regression", lr_model), ("random_forest", rf_model)]:
            pipe = joblib.load(model_input.path)
            preds = pipe.predict(X_test)
            f1 = float(f1_score(y_test, preds, zero_division=0))
            eval_metrics.log_metric(f"{name}_accuracy", float(accuracy_score(y_test, preds)))
            eval_metrics.log_metric(
                f"{name}_precision", float(precision_score(y_test, preds, zero_division=0))
            )
            eval_metrics.log_metric(
                f"{name}_recall", float(recall_score(y_test, preds, zero_division=0))
            )
            eval_metrics.log_metric(f"{name}_f1_score", f1)
            if f1 > best_f1:
                best_f1 = f1
                best_name = name
        return best_name

    @dsl.pipeline(
        name="telecom-churn-kfp-pipeline",
        description="End-to-end Kubeflow Pipeline for Telecom Customer Churn Prediction",
    )
    def telecom_churn_kfp_pipeline(csv_path: str = "data/set2_telecom_churn.csv") -> str:
        load_task = data_loading_op(csv_path=csv_path)
        prep_task = preprocessing_op(raw_dataset=load_task.outputs["raw_dataset"])
        train_task = training_op(train_dataset=prep_task.outputs["train_dataset"])
        eval_task = evaluation_op(
            test_dataset=prep_task.outputs["test_dataset"],
            lr_model=train_task.outputs["lr_model"],
            rf_model=train_task.outputs["rf_model"],
        )
        return eval_task.output


def compile_kfp_pipeline(
    output_path: Path | str = Path(__file__).resolve().parent.parent
    / "artifacts"
    / "telecom_churn_kfp_pipeline.yaml",
) -> Path | None:
    """Compile the KFP v2 pipeline to YAML if kfp is installed."""
    if not KFP_AVAILABLE:
        print("kfp SDK not installed in current Python environment; skipping YAML compilation.")
        return None
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=telecom_churn_kfp_pipeline,
        package_path=str(output_path),
    )
    print(f"Compiled Kubeflow Pipeline YAML to {output_path}")
    return output_path


if __name__ == "__main__":
    compile_kfp_pipeline()
