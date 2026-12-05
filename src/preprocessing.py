"""Data loading and preprocessing utilities for Telecom Churn prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "support_calls"]
CATEGORICAL_FEATURES = ["contract", "internet", "payment"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "churn"


def load_data(data_path: Path | str) -> pd.DataFrame:
    """Load the telecom churn CSV dataset and validate required columns."""
    df = pd.read_csv(data_path)
    expected_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows and standardize target/categorical strings."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip().str.lower()
    cleaned = cleaned[cleaned[TARGET_COLUMN].isin(["yes", "no"])].reset_index(drop=True)
    return cleaned


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split cleaned dataframe into feature matrix X and binary target y."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].map({"no": 0, "yes": 1}).astype(int)
    return X, y


def prepare_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Clean dataset and produce stratified train/test splits."""
    cleaned = clean_data(df)
    X, y = split_features_target(cleaned)
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
