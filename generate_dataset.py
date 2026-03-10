"""
Generate a realistic synthetic Hyderabad house-price dataset.

Why this file exists:
- A machine-learning model needs data, and this project should run independently
  without external paid/private datasets.
- Synthetic generation lets us encode domain logic (location premiums, age effect,
  furnishing impact) so the model learns sensible relationships.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from hyderabad_locations import get_hyderabad_location_config


def _sample_locations(rng: np.random.Generator, n_rows: int) -> np.ndarray:
    """Sample Hyderabad locations with non-uniform probabilities."""
    # Weighted sampling gives realistic listing concentration by locality demand.
    config = get_hyderabad_location_config()
    locations = [name for name, _, _ in config]
    probs = np.array([weight for _, _, weight in config], dtype=float)
    probs = probs / probs.sum()

    # Ensure each locality appears at least once when row budget allows.
    if n_rows >= len(locations):
        guaranteed = np.array(locations, dtype=object)
        remaining = rng.choice(locations, size=n_rows - len(locations), p=probs)
        sampled = np.concatenate([guaranteed, remaining])
        rng.shuffle(sampled)
        return sampled

    # If rows are fewer than locations, sample normally.
    return rng.choice(locations, size=n_rows, p=probs)


def generate_hyderabad_dataset(n_rows: int = 800, seed: int = 42) -> pd.DataFrame:
    """
    Create a synthetic housing dataset with realistic Hyderabad pricing dynamics.

    Parameters:
    - n_rows: Number of rows to generate (keep between 500 and 1000 for this project).
    - seed: Random seed for reproducibility.
    """
    # Reproducibility is critical in ML so model results can be compared fairly.
    rng = np.random.default_rng(seed)

    # Location controls the base price level the most in urban housing markets.
    location = _sample_locations(rng, n_rows)

    # Area range requested in the problem statement.
    area_sqft = rng.integers(600, 5001, size=n_rows)

    # BHK weights skew toward 2/3 BHK as common urban inventory.
    bhk = rng.choice([1, 2, 3, 4], size=n_rows, p=[0.16, 0.40, 0.31, 0.13])

    # Bathrooms usually track BHK; clipping keeps values practical.
    bathrooms = np.clip(
        bhk + rng.choice([-1, 0, 0, 1], size=n_rows, p=[0.12, 0.55, 0.20, 0.13]),
        1,
        5,
    )

    # Floor number up to 30, with more properties in lower-middle floors.
    floor_number = np.clip(rng.normal(loc=7, scale=5, size=n_rows).round().astype(int), 0, 30)

    # Property age: more homes in 1-12 years, fewer very old ones.
    age_years = np.clip(rng.gamma(shape=2.5, scale=4.0, size=n_rows).round().astype(int), 0, 35)

    # Parking: newer/larger houses have slightly higher chance of parking.
    parking_prob = np.clip(0.45 + (area_sqft - 600) / 8000 + (4 - age_years) / 60, 0.30, 0.90)
    parking = np.where(rng.random(n_rows) < parking_prob, "Yes", "No")

    # Furnishing mix reflects typical listing distribution.
    furnishing_status = rng.choice(
        ["Furnished", "Semi-Furnished", "Unfurnished"],
        size=n_rows,
        p=[0.28, 0.47, 0.25],
    )

    # Base rates in Lakhs per sqft (e.g., 0.10 => 10,000 INR/sqft).
    # Using one config source keeps sampling and pricing aligned.
    rate_map: Dict[str, float] = {name: rate for name, rate, _ in get_hyderabad_location_config()}
    location_rate = np.array([rate_map[loc] for loc in location])

    # Structural pricing formula in Lakhs with additive premiums/discounts.
    base_price = area_sqft * location_rate
    bhk_premium = (bhk - 1) * 8.0
    bathroom_premium = (bathrooms - 1) * 3.0
    floor_effect = np.where(floor_number <= 12, floor_number * 0.45, 12 * 0.45 - (floor_number - 12) * 0.2)
    age_discount = np.clip(age_years * 0.7, 0, 30)
    parking_premium = np.where(parking == "Yes", 6.0, 0.0)
    furnishing_premium = np.select(
        [furnishing_status == "Furnished", furnishing_status == "Semi-Furnished"],
        [12.0, 6.0],
        default=0.0,
    )

    # Noise makes the dataset realistic (markets are never perfectly deterministic).
    market_noise = rng.normal(loc=0.0, scale=12.0, size=n_rows)

    # Final target in Lakhs.
    price_lakhs = base_price + bhk_premium + bathroom_premium + floor_effect - age_discount
    price_lakhs = price_lakhs + parking_premium + furnishing_premium + market_noise
    price_lakhs = np.clip(price_lakhs, 18, None).round(2)

    df = pd.DataFrame(
        {
            "location": location,
            "area_sqft": area_sqft,
            "bhk": bhk,
            "bathrooms": bathrooms,
            "floor_number": floor_number,
            "age_years": age_years,
            "parking": parking,
            "furnishing_status": furnishing_status,
            "price_lakhs": price_lakhs,
        }
    )

    # Inject a small portion of missing values so preprocessing demonstrates real needs.
    for col in ["bathrooms", "floor_number", "age_years", "parking", "furnishing_status"]:
        missing_idx = rng.choice(df.index, size=max(8, int(0.02 * n_rows)), replace=False)
        df.loc[missing_idx, col] = np.nan

    # Inject a few outliers to validate the IQR outlier filter.
    outlier_idx = rng.choice(df.index, size=max(5, int(0.01 * n_rows)), replace=False)
    df.loc[outlier_idx, "area_sqft"] *= rng.integers(2, 4, size=len(outlier_idx))
    df.loc[outlier_idx, "price_lakhs"] *= rng.uniform(1.6, 2.5, size=len(outlier_idx))

    return df


def main() -> None:
    """Generate and save dataset to data/hyderabad_house_data.csv."""
    # Keeping the row count in 500-1000 range as requested.
    dataset = generate_hyderabad_dataset(n_rows=800, seed=42)
    output_path = Path("data") / "hyderabad_house_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    print(f"Dataset saved: {output_path.resolve()}")
    print(dataset.head(5).to_string(index=False))
    print(f"\nTotal rows: {len(dataset)}")


if __name__ == "__main__":
    main()
