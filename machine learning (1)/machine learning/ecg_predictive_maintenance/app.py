import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
import streamlit as st

from train_and_evaluate import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    DATA_DIR,
    NUMERIC_FEATURES,
    SCHEMA_PATH,
    TARGET_COL,
    predict_probability,
)


@st.cache_resource(show_spinner=False)
def load_artifacts() -> Tuple[Any, Dict[str, Any]]:
    if not BEST_MODEL_PATH.exists():
        st.error("Best model not found. Run `python train_and_evaluate.py` first.")
        st.stop()
    if not SCHEMA_PATH.exists():
        st.error("Feature schema not found. Run `python train_and_evaluate.py` first.")
        st.stop()

    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    model = joblib.load(BEST_MODEL_PATH)
    return model, schema


def build_input_df(numeric_inputs: Dict[str, float], categorical_inputs: Dict[str, Any]) -> pd.DataFrame:
    row: Dict[str, Any] = {}
    for c in NUMERIC_FEATURES:
        row[c] = float(numeric_inputs[c])
    for c in CATEGORICAL_FEATURES:
        row[c] = categorical_inputs[c]

    return pd.DataFrame([row], columns=ALL_FEATURES)


def main() -> None:
    st.set_page_config(page_title="ECG Predictive Maintenance", layout="centered")
    st.title("Predictive Maintenance of ECG Machine")
    st.caption("Predict maintenance need (0 = no failure, 1 = failure) using the saved best model.")

    model, schema = load_artifacts()

    # --- UI inputs (simple + beginner-friendly) ---
    st.subheader("Enter New Machine Reading")

    with st.form("prediction_form"):
        numeric_inputs: Dict[str, float] = {}
        categorical_inputs: Dict[str, Any] = {}

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Numeric Inputs")
            numeric_inputs["noise_level"] = st.slider("Signal quality / noise level", 0.0, 1.0, 0.25, 0.01)
            numeric_inputs["heart_signal_accuracy"] = st.slider(
                "Heart signal accuracy", 0.0, 1.0, 0.85, 0.01
            )
            numeric_inputs["electrode_condition"] = st.slider(
                "Electrode condition", 0.0, 1.0, 0.8, 0.01
            )
            numeric_inputs["battery_level"] = st.slider("Battery level", 0.0, 1.0, 0.7, 0.01)
            numeric_inputs["device_temperature_c"] = st.number_input(
                "Device temperature (C)", min_value=25.0, max_value=70.0, value=38.5, step=0.1
            )

        with col2:
            st.markdown("#### Usage & Errors")
            numeric_inputs["usage_hours"] = st.number_input(
                "Usage hours (total)", min_value=0.0, max_value=2000.0, value=120.0, step=1.0
            )
            numeric_inputs["error_logs_count"] = st.number_input(
                "Error logs count", min_value=0.0, max_value=500.0, value=6.0, step=1.0
            )
            numeric_inputs["maintenance_history_count"] = st.number_input(
                "Maintenance history count", min_value=0.0, max_value=200.0, value=1.0, step=1.0
            )

            st.markdown("#### Categorical Inputs")
            electrode_options = schema["categorical_values"]["electrode_type"]
            categorical_inputs["electrode_type"] = st.selectbox(
                "Electrode type", options=electrode_options, index=0
            )

            env_options = schema["categorical_values"]["environment"]
            categorical_inputs["environment"] = st.selectbox(
                "Environment", options=env_options, index=0
            )

        submit = st.form_submit_button("Predict Maintenance Need")

    if submit:
        # Basic sanity: ensure integer-like counts are converted nicely
        # (model preprocessing will handle them as numeric features).
        numeric_inputs["error_logs_count"] = float(int(numeric_inputs["error_logs_count"]))
        numeric_inputs["maintenance_history_count"] = float(int(numeric_inputs["maintenance_history_count"]))

        X_new = build_input_df(numeric_inputs, categorical_inputs)
        prob = predict_probability(model, X_new)
        pred = int(model.predict(X_new)[0])

        st.subheader("Prediction Result")
        if pred == 1:
            st.error(f"Failure likely. Maintenance required.")
        else:
            st.success("No failure expected. Maintenance not urgently required.")

        st.write(f"Predicted class (0/1): {pred}")
        st.write(f"Failure probability: {prob:.3f}")

        # Optional: show the raw input so the user can verify what was sent
        with st.expander("Show input values"):
            st.dataframe(X_new)


if __name__ == "__main__":
    main()

