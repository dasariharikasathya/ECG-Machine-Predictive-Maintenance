"""
Quick CLI prediction helper for the saved best model.

Example:
  python predict.py --input_json "{\"noise_level\":0.2,...}"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from train_and_evaluate import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    BEST_MODEL_PATH,
    SCHEMA_PATH,
    NUMERIC_FEATURES,
    TARGET_COL,
    predict_probability,
)


def build_input_dataframe(input_data: Dict[str, Any]) -> pd.DataFrame:
    missing = [c for c in ALL_FEATURES if c not in input_data]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")

    row = {}
    for c in NUMERIC_FEATURES:
        row[c] = float(input_data[c])
    for c in CATEGORICAL_FEATURES:
        row[c] = input_data[c]

    return pd.DataFrame([row], columns=ALL_FEATURES)


def random_example_from_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    example: Dict[str, Any] = {}
    for c in NUMERIC_FEATURES:
        # Make simple range guesses (these are just for demo; Streamlit is the real UI).
        if c in {"noise_level", "heart_signal_accuracy", "electrode_condition", "battery_level"}:
            example[c] = float(rng.uniform(0.05, 0.95))
        elif c == "device_temperature_c":
            example[c] = float(rng.uniform(33, 50))
        elif c == "usage_hours":
            example[c] = float(rng.uniform(0, 500))
        elif c in {"error_logs_count", "maintenance_history_count"}:
            example[c] = float(rng.integers(0, 20))
        else:
            example[c] = float(rng.uniform(0, 1))

    for c in CATEGORICAL_FEATURES:
        options = schema["categorical_values"][c]
        example[c] = options[int(rng.integers(0, len(options)))]
    return example


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json",
        type=str,
        default=None,
        help="JSON string containing all input feature fields.",
    )
    args = parser.parse_args()

    if not BEST_MODEL_PATH.exists() or not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            "Missing artifacts. Run `python train_and_evaluate.py` first to generate the best model."
        )

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    best_pipeline = joblib.load(BEST_MODEL_PATH)

    if args.input_json:
        input_data = json.loads(args.input_json)
    else:
        # Demo fallback: generate an example input using saved categories.
        input_data = random_example_from_schema(schema)

    X_new = build_input_dataframe(input_data)
    prob = predict_probability(best_pipeline, X_new)
    pred = int(best_pipeline.predict(X_new)[0])

    print("---- Prediction Result ----")
    print(f"Predicted class (0=no failure, 1=failure): {pred}")
    print(f"Failure probability: {prob:.3f}")
    print(f"Interpretation: {'Maintenance required' if pred == 1 else 'No failure expected'}")


if __name__ == "__main__":
    main()

