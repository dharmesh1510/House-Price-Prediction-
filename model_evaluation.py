"""
Evaluate trained models and generate diagnostic plots.

Metric interpretation quick guide:
- MAE: average absolute error in Lakhs (lower is better; near 0 is ideal).
- RMSE: like MAE but penalizes large misses more strongly (lower is better).
- R2: proportion of variance explained (closer to 1 is better, 0 means baseline).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

# Force matplotlib cache to a writable project-local directory on restricted systems.
Path("outputs/.mplconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.mplconfig").resolve()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from model_training import train_and_select_best


def _extract_feature_importance(
    trained_pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """
    Build a feature-importance table from the best model.

    Strategy:
    - Use native `feature_importances_` for tree-based models.
    - Use absolute coefficients for linear models.
    - Fallback to permutation importance if neither is available.
    """
    preprocessor = trained_pipeline.named_steps["preprocessor"]
    model = trained_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(np.ravel(model.coef_))
    else:
        # Permutation importance is model-agnostic but slower.
        transformed_X = preprocessor.transform(X_test)
        perm_result = permutation_importance(model, transformed_X, y_test, n_repeats=8, random_state=42)
        importances = perm_result.importances_mean

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return importance_df.sort_values(by="importance", ascending=False).reset_index(drop=True)


def evaluate_and_plot() -> Tuple[pd.DataFrame, str]:
    """
    Train/select best model and create evaluation visuals.

    Returns:
    - model metrics dataframe
    - best model name
    """
    metrics_df, best_model_name, best_pipeline, artifacts = train_and_select_best()

    # Predict once for plotting.
    y_pred = best_pipeline.predict(artifacts.X_test)
    residuals = artifacts.y_test - y_pred

    output_dir = Path("outputs/plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Actual vs Predicted scatter.
    plt.figure(figsize=(8, 6))
    plt.scatter(artifacts.y_test, y_pred, alpha=0.7, edgecolors="k", linewidths=0.3)
    min_val = min(artifacts.y_test.min(), y_pred.min())
    max_val = max(artifacts.y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2)
    plt.xlabel("Actual Price (Lakhs)")
    plt.ylabel("Predicted Price (Lakhs)")
    plt.title(f"Actual vs Predicted Prices ({best_model_name})")
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png", dpi=180)
    plt.close()

    # Plot 2: Feature importance (top 15).
    importance_df = _extract_feature_importance(best_pipeline, artifacts.X_test, artifacts.y_test).head(15)
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature",
        hue="feature",
        orient="h",
        palette="viridis",
        legend=False,
    )
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title(f"Top Feature Importances ({best_model_name})")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=180)
    plt.close()

    # Plot 3: Residual distribution.
    plt.figure(figsize=(8, 6))
    sns.histplot(residuals, bins=30, kde=True, color="#1f77b4")
    plt.axvline(0, color="red", linestyle="--", linewidth=1.5)
    plt.xlabel("Residual Error (Actual - Predicted) in Lakhs")
    plt.ylabel("Frequency")
    plt.title(f"Residual Error Distribution ({best_model_name})")
    plt.tight_layout()
    plt.savefig(output_dir / "residual_distribution.png", dpi=180)
    plt.close()

    return metrics_df, best_model_name


def main() -> None:
    """Run full model evaluation workflow."""
    # Execute full evaluation and receive leaderboard + winner model.
    metrics_df, best_name = evaluate_and_plot()
    print("Model Metrics:")
    print(metrics_df.to_string(index=False))
    print("\nMetric Quality Guide:")
    print("- Good MAE/RMSE: as low as possible; depends on price range. Single-digit Lakhs is strong here.")
    print("- Good R2: > 0.80 is generally strong for housing tabular models.")
    print(f"\nBest model: {best_name}")
    print("Saved plots:")
    print("- outputs/plots/actual_vs_predicted.png")
    print("- outputs/plots/feature_importance.png")
    print("- outputs/plots/residual_distribution.png")


if __name__ == "__main__":
    main()
