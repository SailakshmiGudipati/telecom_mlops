"""Exploratory Data Analysis (EDA) for the Telecom Churn dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "set2_telecom_churn.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"


def run_eda(
    data_path: Path | str = DEFAULT_DATA_PATH,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Load dataset, compute EDA summary statistics, and generate plots."""
    data_path = Path(data_path)
    artifacts_dir = Path(artifacts_dir)
    plots_dir = artifacts_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    shape = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    missing_values = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicate_count = int(df.duplicated().sum())

    numeric_summary = df.describe(include="number").round(4).to_dict()
    categorical_summary = {}
    for col in df.select_dtypes(include=["object", "category", "string"]).columns:
        categorical_summary[col] = {
            str(k): int(v) for k, v in df[col].value_counts(dropna=False).items()
        }

    churn_counts = {str(k): int(v) for k, v in df["churn"].value_counts().items()}
    churn_percentages = {
        str(k): round(float(v) * 100, 2)
        for k, v in df["churn"].value_counts(normalize=True).items()
    }

    # Plot 1: Churn distribution
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    order = ["no", "yes"]
    palette = {"no": "#2ecc71", "yes": "#e74c3c"}
    sns.countplot(
        data=df, x="churn", order=order, hue="churn", palette=palette, legend=False, ax=ax
    )
    total = len(df)
    for patch in ax.patches:
        count = int(patch.get_height())
        pct = 100.0 * count / total
        ax.annotate(
            f"{count} ({pct:.1f}%)",
            (patch.get_x() + patch.get_width() / 2.0, count),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Customer Churn Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, max(churn_counts.values()) * 1.15)
    fig.tight_layout()
    churn_dist_plot = plots_dir / "churn_distribution.png"
    fig.savefig(churn_dist_plot, dpi=150)
    plt.close(fig)

    # Plot 2: Relationship between Contract Type, Tenure, and Churn
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    contract_order = ["monthly", "one_year", "two_year"]
    sns.countplot(
        data=df,
        x="contract",
        hue="churn",
        order=contract_order,
        hue_order=["no", "yes"],
        palette=palette,
        ax=axes[0],
    )
    axes[0].set_title("Churn by Contract Type", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Contract Type")
    axes[0].set_ylabel("Customer Count")

    sns.boxplot(
        data=df,
        x="churn",
        y="tenure_months",
        order=order,
        hue="churn",
        palette=palette,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Customer Tenure vs Churn", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Churn")
    axes[1].set_ylabel("Tenure (Months)")

    fig.tight_layout()
    relationship_plot = plots_dir / "customer_details_vs_churn.png"
    fig.savefig(relationship_plot, dpi=150)
    plt.close(fig)

    # Contract churn rates for summary insights
    contract_churn_rate = (
        df.groupby("contract")["churn"]
        .apply(lambda s: round(float((s == "yes").mean() * 100), 2))
        .to_dict()
    )

    report = {
        "dataset_path": str(data_path),
        "shape": shape,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "total_missing": int(sum(missing_values.values())),
        "duplicate_records": duplicate_count,
        "churn_counts": churn_counts,
        "churn_percentages": churn_percentages,
        "contract_churn_rate_pct": contract_churn_rate,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "plots": {
            "churn_distribution": str(churn_dist_plot),
            "customer_details_vs_churn": str(relationship_plot),
        },
    }

    report_path = artifacts_dir / "eda_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== EDA SUMMARY ===")
    print(f"Shape: {shape['rows']} rows x {shape['columns']} columns")
    print(f"Data Types: {dtypes}")
    print(f"Missing Values (total={report['total_missing']}): {missing_values}")
    print(f"Duplicate Records: {duplicate_count}")
    print(f"Churn Distribution: {churn_counts} ({churn_percentages})")
    print(f"Contract Churn Rates (%): {contract_churn_rate}")
    print("\nNumeric Summary Statistics:")
    print(df.describe(include="number").round(2))
    print(f"\nSaved EDA report to {report_path}")
    print(f"Saved plots to {plots_dir}")

    return report


if __name__ == "__main__":
    run_eda()
