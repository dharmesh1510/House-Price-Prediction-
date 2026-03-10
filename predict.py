"""
Prediction module for Hyderabad house prices.

This file exposes:
predict_price(location, area_sqft, bhk, bathrooms, age, parking, furnishing)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd

MODEL_PATH = Path("models/house_price_model.pkl")
METADATA_PATH = Path("models/model_metadata.json")


def _load_assets():
    """Load trained model and metadata from disk."""
    # Without loading these assets, we cannot map user inputs to a learned prediction.
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run `python model_training.py` first.")
    if not METADATA_PATH.exists():
        raise FileNotFoundError("Model metadata not found. Run `python model_training.py` first.")

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def _build_confidence_note(area_sqft: float, age: float, location: str, metadata: dict) -> str:
    """Create a simple confidence message based on whether input is in training range."""
    # Inputs outside known ranges are extrapolation and usually less reliable.
    in_area_range = metadata["area_min"] <= area_sqft <= metadata["area_max"]
    in_age_range = metadata["age_min"] <= age <= metadata["age_max"]
    known_location = location in metadata["known_locations"]

    if in_area_range and in_age_range and known_location:
        return "High confidence: input resembles training data patterns."
    if (in_area_range and known_location) or (in_area_range and in_age_range):
        return "Medium confidence: some fields are near training boundaries."
    return "Low confidence: one or more fields are outside typical training patterns."


def predict_price(
    location,
    area_sqft,
    bhk,
    bathrooms,
    age,
    parking,
    furnishing,
) -> Tuple[float, str]:
    """
    Predict house price in Lakhs and return a confidence note.

    Note:
    - Floor number is not part of this required function signature.
    - We use median training floor as a neutral default.
    """
    # Load model artifacts every call for simplicity and reliability.
    model, metadata = _load_assets()

    # Build one-row dataframe with feature names expected by the trained pipeline.
    # If this mapping is wrong, prediction would fail due to schema mismatch.
    input_df = pd.DataFrame(
        [
            {
                "location": location,
                "area_sqft": float(area_sqft),
                "bhk": int(bhk),
                "bathrooms": int(bathrooms),
                "floor_number": float(metadata["default_floor_number"]),
                "age_years": float(age),
                "parking": parking,
                "furnishing_status": furnishing,
            }
        ]
    )

    # Predict returns a numeric value in Lakhs because target was trained in Lakhs.
    prediction_lakhs = float(model.predict(input_df)[0])
    confidence_note = _build_confidence_note(float(area_sqft), float(age), str(location), metadata)
    return round(prediction_lakhs, 2), confidence_note


def main() -> None:
    """Simple CLI demo for quick testing."""
    # This sample call acts as a smoke test for inference after training.
    sample_price, note = predict_price(
        location="Gachibowli",
        area_sqft=1650,
        bhk=3,
        bathrooms=3,
        age=5,
        parking="Yes",
        furnishing="Semi-Furnished",
    )
    print(f"Predicted Price: {sample_price} Lakhs")
    print(f"Confidence: {note}")


if __name__ == "__main__":
    main()
