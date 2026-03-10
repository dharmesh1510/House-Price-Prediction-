"""
Data preprocessing utilities for Hyderabad house price prediction.

This module is intentionally educational. For each preprocessing step we include:
1) WHY the step is needed.
2) WHAT happens if we skip it.
3) HOW it improves model performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hyderabad_locations import ALL_HYDERABAD_LOCALITIES


@dataclass
class PreprocessingArtifacts:
    """Container for all artifacts needed by training/evaluation modules."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    numeric_features: List[str]
    categorical_features: List[str]
    reference_stats: Dict[str, float | List[str]]


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    """
    Load dataset from CSV.

    WHY:
    - Keeps file loading logic in one place for reuse and easier testing.
    WHAT IF SKIPPED:
    - Every script duplicates CSV loading, increasing bugs and inconsistency.
    HOW IT HELPS:
    - A single source of truth improves reliability and maintainability.
    """
    # Reading from CSV keeps the function deterministic and reusable.
    return pd.read_csv(data_path)


def remove_outliers_iqr(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Remove outliers using IQR method on selected columns.

    WHY:
    - Extreme values can disproportionately influence model fitting, especially
      linear models and distance-sensitive methods.
    WHAT IF SKIPPED:
    - RMSE can inflate, learned relationships become unstable, and predictions
      can become less trustworthy for normal properties.
    HOW IT HELPS:
    - Filtering improbable extremes improves robustness and generalization.
    """
    filtered_df = df.copy()

    for col in columns:
        # Q1 and Q3 define the "middle spread" of the data.
        q1 = filtered_df[col].quantile(0.25)
        q3 = filtered_df[col].quantile(0.75)
        iqr = q3 - q1

        # Standard IQR bounds: values outside are treated as outliers.
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        filtered_df = filtered_df[(filtered_df[col] >= lower) & (filtered_df[col] <= upper)]

    return filtered_df


def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    """
    Build preprocessing pipeline for numeric + categorical features.

    WHY:
    - Models need numerical arrays; raw categorical text cannot be consumed directly.
    - Numeric variables should be scaled for fair contribution to optimization.
    WHAT IF SKIPPED:
    - Training may fail on string columns.
    - Larger-scale features (like area) can dominate optimization-sensitive models.
    HOW IT HELPS:
    - OneHotEncoder safely transforms categories into machine-readable vectors.
    - StandardScaler normalizes numeric spread for better training dynamics.
    """
    # Numeric pipeline:
    # - Median imputation handles missing numeric values with low sensitivity to outliers.
    # - Standard scaling gives zero-mean, unit-variance features.
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical pipeline:
    # - Most-frequent imputation fills missing category values.
    # - One-hot encoding avoids fake ordinal relationship between categories.
    # We pin location categories to full Hyderabad catalog so all areas are supported.
    encoder_categories = [
        sorted(ALL_HYDERABAD_LOCALITIES),
        ["No", "Yes"],
        ["Furnished", "Semi-Furnished", "Unfurnished"],
    ]
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", categories=encoder_categories)),
        ]
    )

    # ColumnTransformer applies the right transform to the right set of columns.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def prepare_data(data_path: str | Path = "data/hyderabad_house_data.csv") -> PreprocessingArtifacts:
    """
    End-to-end preprocessing for training.

    Includes:
    - Missing value handling
    - Outlier removal (IQR)
    - Train-test split (80/20)
    - Categorical encoding (One-Hot)
    - Feature scaling (StandardScaler)

    Why split before fitting preprocessors:
    - Prevents data leakage by ensuring test distribution does not influence fit stats.
    """
    df = load_dataset(data_path)

    # Split features and target.
    X = df.drop(columns=["price_lakhs"])
    y = df["price_lakhs"]

    # Train-test split:
    # WHY:
    # - We need an unseen set to estimate real-world performance.
    # WHAT IF SKIPPED:
    # - We might report over-optimistic scores from memorization.
    # HOW IT HELPS:
    # - Gives an honest generalization check (80/20 as requested).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Outlier removal is done only on training data to avoid touching test data.
    train_df = X_train.copy()
    train_df["price_lakhs"] = y_train.values

    # We focus on columns where outliers are most harmful.
    train_df = remove_outliers_iqr(
        train_df,
        columns=["area_sqft", "age_years", "floor_number", "price_lakhs"],
    )

    X_train = train_df.drop(columns=["price_lakhs"])
    y_train = train_df["price_lakhs"]

    numeric_features = ["area_sqft", "bhk", "bathrooms", "floor_number", "age_years"]
    categorical_features = ["location", "parking", "furnishing_status"]
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    # Store metadata that helps prediction and confidence messaging.
    reference_stats: Dict[str, float | List[str]] = {
        "default_floor_number": float(X_train["floor_number"].median(skipna=True)),
        "area_min": float(X_train["area_sqft"].min(skipna=True)),
        "area_max": float(X_train["area_sqft"].max(skipna=True)),
        "age_min": float(X_train["age_years"].min(skipna=True)),
        "age_max": float(X_train["age_years"].max(skipna=True)),
        # Expose full city list so UI/predict API can offer complete area coverage.
        "known_locations": sorted(ALL_HYDERABAD_LOCALITIES),
    }

    return PreprocessingArtifacts(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        reference_stats=reference_stats,
    )


if __name__ == "__main__":
    # Small runnable check so users can quickly validate preprocessing.
    artifacts = prepare_data("data/hyderabad_house_data.csv")
    print(f"Train rows after outlier filtering: {len(artifacts.X_train)}")
    print(f"Test rows: {len(artifacts.X_test)}")
