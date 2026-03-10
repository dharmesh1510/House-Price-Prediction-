"""
Flask web app for Hyderabad house price prediction.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from hyderabad_locations import ALL_HYDERABAD_LOCALITIES, get_hyderabad_location_config
from predict import predict_price

METADATA_PATH = Path("models/model_metadata.json")
METRICS_PATH = Path("outputs/model_metrics.csv")
DEFAULT_LOCATIONS = sorted(ALL_HYDERABAD_LOCALITIES)
FEATURED_LOCATIONS = [
    "Madhapur",
    "Gachibowli",
    "HITEC City",
    "Kondapur",
    "Banjara Hills",
    "Jubilee Hills",
    "Kukatpally",
    "Kokapet",
]

app = Flask(__name__)


def _load_locations() -> list[str]:
    """Load location options from metadata file or fallback defaults."""
    # Metadata contains categories used by the model; using them avoids mismatch.
    if METADATA_PATH.exists():
        data = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        model_locations = data.get("known_locations", [])
        # Union ensures full city list appears even if a model was trained with fewer areas.
        return sorted(set(DEFAULT_LOCATIONS).union(set(model_locations)))
    # Fallback ensures UI still renders before training artifacts are generated.
    return DEFAULT_LOCATIONS


def _load_metadata() -> dict:
    """Load saved model metadata when available for UI copy and defaults."""
    # UI text should reflect actual trained artifacts rather than hardcoded claims.
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def _load_metrics() -> list[dict]:
    """Load model comparison metrics for the Insights section."""
    # Reading the saved leaderboard keeps UI aligned with the latest training run.
    if not METRICS_PATH.exists():
        return []

    with METRICS_PATH.open("r", encoding="utf-8", newline="") as metrics_file:
        reader = csv.DictReader(metrics_file)
        rows = []
        for row in reader:
            rows.append(
                {
                    "model": row["Model"],
                    "mae": round(float(row["MAE"]), 2),
                    "rmse": round(float(row["RMSE"]), 2),
                    "r2": round(float(row["R2"]), 3),
                }
            )
        return rows


def _build_coverage_summary() -> dict:
    """Summarize locality coverage bands for the Coverage section."""
    # The master location config already encodes synthetic market tiers via rate levels.
    premium = 0
    high = 0
    balanced = 0
    growth = 0

    for _, rate, _ in get_hyderabad_location_config():
        if rate >= 0.13:
            premium += 1
        elif rate >= 0.10:
            high += 1
        elif rate >= 0.07:
            balanced += 1
        else:
            growth += 1

    return {
        "premium_count": premium,
        "high_count": high,
        "balanced_count": balanced,
        "growth_count": growth,
    }


@app.route("/", methods=["GET"])
def index():
    """Render the main prediction page."""
    # We pass options and lightweight metadata so the UI can stay factual.
    metadata = _load_metadata()
    metrics = _load_metrics()
    coverage = _build_coverage_summary()
    locations = _load_locations()
    featured_locations = [loc for loc in FEATURED_LOCATIONS if loc in locations]
    default_location = featured_locations[0] if featured_locations else locations[0]
    return render_template(
        "index.html",
        locations=locations,
        featured_locations=featured_locations,
        default_location=default_location,
        location_count=len(locations),
        best_model_name=metadata.get("best_model_name", "Trained Regressor"),
        metrics=metrics,
        area_min=int(metadata.get("area_min", 600)),
        area_max=int(metadata.get("area_max", 5000)),
        age_max=int(metadata.get("age_max", 35)),
        coverage=coverage,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Accept form JSON, run model inference, and return predicted price."""
    try:
        # Parse JSON payload sent from frontend JavaScript.
        payload = request.get_json(force=True)
        location = str(payload.get("location", "")).strip()
        area_sqft = float(payload.get("area_sqft", 0))
        bhk = int(payload.get("bhk", 0))
        bathrooms = int(payload.get("bathrooms", 0))
        age = int(payload.get("age", 0))
        parking = str(payload.get("parking", "")).strip()
        furnishing = str(payload.get("furnishing", "")).strip()

        # Basic input validation prevents invalid model calls and returns clear errors.
        if not location:
            return jsonify({"ok": False, "error": "Location is required."}), 400
        if area_sqft < 600 or area_sqft > 5000:
            return jsonify({"ok": False, "error": "Area must be between 600 and 5000 sq.ft."}), 400
        if bhk not in [1, 2, 3, 4]:
            return jsonify({"ok": False, "error": "BHK must be 1, 2, 3, or 4."}), 400
        if bathrooms < 1 or bathrooms > 5:
            return jsonify({"ok": False, "error": "Bathrooms must be between 1 and 5."}), 400
        if age < 0 or age > 35:
            return jsonify({"ok": False, "error": "Age must be between 0 and 35 years."}), 400
        if parking not in ["Yes", "No"]:
            return jsonify({"ok": False, "error": "Parking must be Yes or No."}), 400
        if furnishing not in ["Furnished", "Semi-Furnished", "Unfurnished"]:
            return jsonify({"ok": False, "error": "Invalid furnishing status."}), 400

        # Model returns predicted price in Lakhs and a confidence note.
        predicted_lakhs, confidence_note = predict_price(
            location=location,
            area_sqft=area_sqft,
            bhk=bhk,
            bathrooms=bathrooms,
            age=age,
            parking=parking,
            furnishing=furnishing,
        )
        return jsonify(
            {
                "ok": True,
                "predicted_lakhs": predicted_lakhs,
                "confidence_note": confidence_note,
            }
        )
    except FileNotFoundError as err:
        # Missing model is a setup issue, so we return actionable instruction.
        return jsonify({"ok": False, "error": f"{err} Run: python model_training.py"}), 500
    except Exception as err:
        # Generic handler keeps API stable and prevents raw stack traces in browser.
        return jsonify({"ok": False, "error": f"Prediction failed: {err}"}), 500


if __name__ == "__main__":
    # Railway provides PORT dynamically; local runs still default to 5000.
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
