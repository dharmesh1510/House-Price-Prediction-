"""
Train and compare house-price regression models.

Educational intent:
- Explain algorithm choices in practical language.
- Explain key parameters and their role.
- Save deployable model artifact with preprocessing included.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from data_preprocessing import PreprocessingArtifacts, prepare_data

try:
    # XGBoost is a strong gradient boosting implementation for tabular data.
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except Exception:
    # Fallback keeps project runnable even if xgboost is not installed yet.
    XGBOOST_AVAILABLE = False


def _build_models() -> Dict[str, object]:
    """
    Create model instances to compare.

    Why these algorithms:
    - Linear Regression: baseline, interpretable, fast.
    - Random Forest: captures nonlinear interactions and is robust to noise.
    - Gradient Boosting/XGBoost: often top-performing for structured tabular data.
    """
    # Linear Regression learns one global weighted equation.
    linear_model = LinearRegression()

    # RandomForestRegressor builds many decision trees and averages predictions.
    # n_estimators: number of trees; more trees reduce variance (up to a point).
    # max_depth: limits tree depth to reduce overfitting.
    # min_samples_split/min_samples_leaf: regularization via minimum node sizes.
    # n_jobs=-1: use all CPU cores for faster training.
    rf_model = RandomForestRegressor(
        n_estimators=350,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )

    if XGBOOST_AVAILABLE:
        # XGBRegressor builds trees sequentially; each tree corrects prior errors.
        # learning_rate: shrink each step to improve generalization.
        # max_depth: complexity per tree.
        # subsample / colsample_bytree: stochastic regularization.
        # reg_lambda: L2 regularization on leaf weights.
        gb_model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=42,
        )
        gb_name = "XGBoost Regressor"
    else:
        # sklearn fallback keeps script functional when xgboost package is absent.
        gb_model = GradientBoostingRegressor(
            n_estimators=350,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
            loss="squared_error",
        )
        gb_name = "Gradient Boosting Regressor (sklearn fallback)"

    return {
        "Linear Regression": linear_model,
        "Random Forest Regressor": rf_model,
        gb_name: gb_model,
    }


def _evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute MAE, RMSE, and R2.

    MAE: average absolute prediction error in Lakhs.
    RMSE: square-root error, penalizes large misses more strongly.
    R2: explained variance fraction (closer to 1 is better).
    """
    # MAE gives the average absolute miss in the same unit as target (Lakhs).
    mae = mean_absolute_error(y_true, y_pred)
    # RMSE emphasizes larger mistakes by squaring errors before averaging.
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # R2 tells how much target variance is explained by the model.
    r2 = r2_score(y_true, y_pred)
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}


def train_and_select_best(
    data_path: str | Path = "data/hyderabad_house_data.csv",
    model_output_path: str | Path = "models/house_price_model.pkl",
    metadata_output_path: str | Path = "models/model_metadata.json",
    metrics_output_path: str | Path = "outputs/model_metrics.csv",
) -> Tuple[pd.DataFrame, str, Pipeline, PreprocessingArtifacts]:
    """
    Train all configured models and save the best one.

    Returns:
    - metrics dataframe
    - best model name
    - best trained pipeline
    - preprocessing artifacts
    """
    # Prepare training/test data and preprocessing transformer.
    artifacts = prepare_data(data_path)

    model_candidates = _build_models()
    trained_pipelines: Dict[str, Pipeline] = {}
    metrics_rows = []

    # Train each model inside one unified pipeline.
    for model_name, model in model_candidates.items():
        # Pipeline ensures identical preprocessing across models.
        pipeline = Pipeline(
            steps=[
                ("preprocessor", artifacts.preprocessor),
                ("model", model),
            ]
        )

        # Fit model on training data.
        pipeline.fit(artifacts.X_train, artifacts.y_train)
        trained_pipelines[model_name] = pipeline

        # Predict on held-out test set for fair comparison.
        preds = pipeline.predict(artifacts.X_test)
        score_dict = _evaluate_predictions(artifacts.y_test, preds)
        metrics_rows.append({"Model": model_name, **score_dict})

    # Build comparison table.
    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    best_model_name = str(metrics_df.loc[0, "Model"])
    best_pipeline = trained_pipelines[best_model_name]

    # Save best pipeline for inference (includes fitted preprocessor + fitted model).
    model_output_path = Path(model_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)

    # Save metrics table for reporting.
    metrics_output_path = Path(metrics_output_path)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_output_path, index=False)

    # Save metadata that helps prediction confidence and UI defaults.
    metadata = {
        "best_model_name": best_model_name,
        "default_floor_number": artifacts.reference_stats["default_floor_number"],
        "area_min": artifacts.reference_stats["area_min"],
        "area_max": artifacts.reference_stats["area_max"],
        "age_min": artifacts.reference_stats["age_min"],
        "age_max": artifacts.reference_stats["age_max"],
        "known_locations": artifacts.reference_stats["known_locations"],
    }
    metadata_output_path = Path(metadata_output_path)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metrics_df, best_model_name, best_pipeline, artifacts


def main() -> None:
    """CLI entry point for training."""
    # Train all models, select best by RMSE, and print comparison table.
    metrics_df, best_name, _, _ = train_and_select_best()
    print("Model comparison (lower MAE/RMSE is better, higher R2 is better):")
    print(metrics_df.to_string(index=False))
    print(f"\nBest model saved to: {Path('models/house_price_model.pkl').resolve()}")
    print(f"Best model: {best_name}")


if __name__ == "__main__":
    main()
