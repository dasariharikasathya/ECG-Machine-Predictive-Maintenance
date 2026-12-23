"""
End-to-end pipeline:
1) Generate a realistic synthetic ECG machine dataset
2) Preprocess it (missing values, scaling, encoding)
3) Train and compare multiple ML models
4) Evaluate using accuracy/precision/recall/F1 + confusion matrix
5) Pick the best model and save it
6) Create beginner-friendly plots and an artifacts bundle for Streamlit
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


TARGET_COL = "machine_failure"  # 0 = no failure, 1 = failure

# Feature names used by the dataset and the prediction UI
NUMERIC_FEATURES = [
    "noise_level",
    "heart_signal_accuracy",
    "electrode_condition",
    "battery_level",
    "device_temperature_c",
    "usage_hours",
    "error_logs_count",
    "maintenance_history_count",
]

CATEGORICAL_FEATURES = [
    "electrode_type",  # categorical encoding demo
    "environment",  # categorical encoding demo
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
OUTPUTS_DIR = BASE_DIR / "outputs"

DATA_PATH = DATA_DIR / "ecg_machine_dataset.csv"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
SCHEMA_PATH = ARTIFACTS_DIR / "feature_schema.json"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_dataset(n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """
    Creates a synthetic but realistic dataset for ECG machine monitoring.

    The target is generated from a probability model (risk score) so that
    features like noise level, electrode condition, battery, temperature,
    and error logs influence failure probability.
    """
    rng = np.random.default_rng(random_state)

    # --- Simple categorical generators ---
    electrode_types = np.array(["Ag/AgCl", "Gel", "Dry"])
    electrode_type_probs = np.array([0.55, 0.35, 0.10])  # Dry tends to be less stable
    electrode_type = rng.choice(electrode_types, size=n_samples, p=electrode_type_probs)

    environments = np.array(["indoor", "outdoor"])
    environment = rng.choice(environments, size=n_samples, p=np.array([0.8, 0.2]))

    # --- Base health / device state signals ---
    usage_hours = rng.uniform(0, 500, size=n_samples)

    # Electrode condition: usually good, sometimes degraded
    electrode_condition_good = rng.beta(8, 3, size=n_samples)  # skewed to high values
    degradation_mask = rng.random(n_samples) < 0.12  # 12% chance of poor electrode condition
    electrode_condition = electrode_condition_good.copy()
    electrode_condition[degradation_mask] = rng.beta(2.5, 5.0, size=degradation_mask.sum())

    # Temperature rises with usage and also with noisy operation
    environment_temp_bonus = np.where(environment == "outdoor", 0.9, 0.0)
    noise_context = rng.normal(0, 0.05, size=n_samples)

    # Create noise_level first (because heart accuracy + temperature depend on it)
    # Higher noise => lower electrode condition
    electrode_type_noise_bonus = np.select(
        [electrode_type == "Dry", electrode_type == "Gel", electrode_type == "Ag/AgCl"],
        [0.18, 0.08, 0.00],
        default=0.0,
    )
    environment_noise_bonus = np.where(environment == "outdoor", 0.10, 0.00)
    noise_level = (
        1.0 - electrode_condition
        + electrode_type_noise_bonus
        + environment_noise_bonus
        + rng.normal(0, 0.04, size=n_samples)
    )
    noise_level = np.clip(noise_level, 0.0, 1.0)

    # Heart signal accuracy: decreases as noise increases, improved by better electrodes
    heart_signal_accuracy = (
        1.0 - 0.75 * noise_level + 0.25 * electrode_condition + rng.normal(0, 0.03, size=n_samples)
    )
    heart_signal_accuracy = np.clip(heart_signal_accuracy, 0.0, 1.0)

    device_temperature_c = (
        36.3
        + 0.026 * usage_hours / 1.0
        + 0.7 * noise_level
        + 0.9 * (1.0 - electrode_condition)
        + environment_temp_bonus
        + rng.normal(0, 0.55, size=n_samples)
        + 0.15 * noise_context
    )
    device_temperature_c = np.clip(device_temperature_c, 30.0, 60.0)

    # Error logs: influenced by noise, temperature stress, and poor electrodes
    lambda_errors = (
        0.6
        + 6.5 * noise_level
        + 7.0 * (1.0 - electrode_condition)
        + 0.08 * np.maximum(0.0, device_temperature_c - 37.0)
        + 0.0022 * usage_hours
    )
    error_logs_count = rng.poisson(lam=np.clip(lambda_errors, 0.1, 50.0)).astype(int)

    # Battery decreases with usage and also with higher error rate (more processing attempts)
    battery_level = (
        0.96
        - 0.0015 * usage_hours
        - 0.02 * error_logs_count
        - 0.010 * np.maximum(0.0, device_temperature_c - 37.0)
        + rng.normal(0, 0.03, size=n_samples)
    )
    battery_level = np.clip(battery_level, 0.02, 1.0)

    # Maintenance history: more usage + more errors => more maintenance events
    lambda_maint = 0.25 + usage_hours / 140.0 + error_logs_count / 6.5 + (1.0 - electrode_condition) * 1.4
    maintenance_history_count = rng.poisson(lam=np.clip(lambda_maint, 0.0, 20.0)).astype(int)
    maintenance_history_count = np.clip(maintenance_history_count, 0, 25)

    # --- Failure target generator ---
    # Risk increases with noise, poor electrodes, low battery, high temperature stress,
    # higher error logs, and more maintenance events (suggesting ongoing issues).
    electrode_type_risk = np.select(
        [electrode_type == "Dry", electrode_type == "Gel", electrode_type == "Ag/AgCl"],
        [0.35, 0.15, 0.0],
        default=0.0,
    )
    environment_risk = np.where(environment == "outdoor", 0.25, 0.0)

    risk_score = (
        1.35 * noise_level
        + 1.15 * (1.0 - electrode_condition)
        + 1.05 * (1.0 - battery_level)
        + 0.25 * (np.maximum(0.0, device_temperature_c - 37.0) / 6.0)
        + 0.22 * np.log1p(error_logs_count)
        + 0.18 * np.log1p(maintenance_history_count)
        + electrode_type_risk
        + environment_risk
        - 0.85 * heart_signal_accuracy
    )

    # Convert risk score to probability.
    # Intercept chosen so that we get a reasonable failure rate for ML evaluation.
    failure_prob = sigmoid((risk_score - 1.9) * 1.6)
    machine_failure = (rng.random(n_samples) < failure_prob).astype(int)

    # Assemble the dataset
    df = pd.DataFrame(
        {
            "noise_level": noise_level,
            "heart_signal_accuracy": heart_signal_accuracy,
            "electrode_condition": electrode_condition,
            "battery_level": battery_level,
            "device_temperature_c": device_temperature_c,
            "usage_hours": usage_hours,
            "error_logs_count": error_logs_count,
            "maintenance_history_count": maintenance_history_count,
            "electrode_type": electrode_type,
            "environment": environment,
            TARGET_COL: machine_failure,
        }
    )

    # Introduce missing values (realistic sensor / logging issues)
    numeric_missing_rate = {
        "noise_level": 0.02,
        "heart_signal_accuracy": 0.02,
        "electrode_condition": 0.015,
        "battery_level": 0.02,
        "device_temperature_c": 0.015,
        "usage_hours": 0.01,
        "error_logs_count": 0.03,
        "maintenance_history_count": 0.02,
    }
    for col, rate in numeric_missing_rate.items():
        mask = rng.random(n_samples) < rate
        df.loc[mask, col] = np.nan

    # Missing categorical values
    for col in CATEGORICAL_FEATURES:
        mask = rng.random(n_samples) < 0.01
        df.loc[mask, col] = np.nan

    return df


def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    """
    Preprocessing pipeline:
    - Numeric: impute missing with median, then scale
    - Categorical: impute missing with most frequent, then one-hot encode
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor


def get_model_pipelines(
    preprocessor: ColumnTransformer, random_state: int = 42
) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {}

    models["Logistic Regression"] = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=2500,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    models["Random Forest"] = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=450,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    models["Decision Tree"] = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                DecisionTreeClassifier(
                    max_depth=10,
                    min_samples_leaf=8,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    models["Support Vector Machine (SVM)"] = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                SVC(
                    kernel="rbf",
                    C=2.0,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    return models


@dataclass
class ModelResult:
    model_name: str
    pipeline: Pipeline
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: np.ndarray


def evaluate_model(model_name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> ModelResult:
    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)

    cm = confusion_matrix(y_test, preds)
    return ModelResult(
        model_name=model_name,
        pipeline=pipeline,
        accuracy=float(acc),
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        confusion=cm,
    )


def ensure_dirs() -> None:
    for p in [DATA_DIR, ARTIFACTS_DIR, OUTPUTS_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> np.ndarray:
    """
    Returns the output feature names after preprocessing (important for
    feature importance plots for models using coef_ or feature_importances_).
    """
    return preprocessor.get_feature_names_out()


def get_feature_importances_for_best(
    best_pipeline: Pipeline,
    preprocessor: ColumnTransformer,
    numeric_features: List[str],
    categorical_features: List[str],
    X_for_importance: pd.DataFrame,
    y_for_importance: pd.Series,
    top_n: int = 18,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Produces (feature_names, importances) for the best model.
    Supports:
    - Tree-based: feature_importances_
    - Logistic: abs(coef_)
    - Otherwise: permutation_importance fallback (uses original columns)
    """
    estimator = best_pipeline.named_steps["model"]

    # Case 1: Tree-based models
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        feature_names = get_transformed_feature_names(preprocessor)
    # Case 2: Linear-ish models
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_)
        if coef.ndim == 2 and coef.shape[0] == 1:
            coef = coef[0]
        importances = np.abs(coef).astype(float)
        feature_names = get_transformed_feature_names(preprocessor)
    # Fallback: permutation importance on original feature columns
    else:
        perm = permutation_importance(
            best_pipeline,
            X_for_importance,
            y_for_importance,
            n_repeats=8,
            random_state=seed,
            scoring="f1",
        )
        importances = perm.importances_mean.astype(float)
        feature_names = np.array(X_for_importance.columns, dtype=str)

    # Pick top N for readability
    idx = np.argsort(importances)[::-1][:top_n]
    return feature_names[idx], importances[idx]


def plot_feature_importances(feature_names: np.ndarray, importances: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances, y=feature_names, orient="h")
    plt.title("Top Feature Importances (Best Model)")
    plt.xlabel("Importance (model-dependent)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_accuracy_comparison(results_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    sns.barplot(data=results_df, x="accuracy", y="model")
    plt.title("Accuracy Comparison Across Models")
    plt.xlabel("Accuracy")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_confusion_matrix_heatmap(
    cm: np.ndarray, model_name: str, output_path: Path, labels: List[str] = ["0 (No Failure)", "1 (Failure)"]
) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix Heatmap: {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0.5, 1.5], labels)
    plt.yticks([0.5, 1.5], labels)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def predict_probability(best_pipeline: Pipeline, X: pd.DataFrame) -> float:
    estimator = best_pipeline.named_steps["model"]

    if hasattr(estimator, "predict_proba"):
        proba = best_pipeline.predict_proba(X)[0, 1]
        return float(proba)

    # SVC without probability would land here, but we enabled probability=True.
    if hasattr(estimator, "decision_function"):
        decision = float(best_pipeline.decision_function(X)[0])
        return float(sigmoid(np.array([decision]))[0])

    # Last resort
    preds = int(best_pipeline.predict(X)[0])
    return float(preds)


def save_feature_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Saves metadata needed by Streamlit:
    - which columns are numeric/categorical
    - allowed categories for dropdowns
    """
    schema = {
        "target_col": TARGET_COL,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_values": {},
    }
    for col in CATEGORICAL_FEATURES:
        # Drop NaN and keep sorted unique values for stable UI
        schema["categorical_values"][col] = sorted(df[col].dropna().unique().tolist())

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SCHEMA_PATH, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    return schema


def main() -> None:
    ensure_dirs()
    sns.set_theme(style="whitegrid")

    # =============================
    # 1) Dataset generation
    # =============================
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_dataset(n_samples=2500, random_state=42)
        df.to_csv(DATA_PATH, index=False)

    failure_rate = df[TARGET_COL].mean()
    print(f"Dataset: {len(df)} rows | Failure rate: {failure_rate:.3f}")

    # Save feature schema for the Streamlit UI
    schema = save_feature_schema(df)

    # =============================
    # 2) Preprocessing
    # =============================
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()

    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    # =============================
    # 3) Model training
    # =============================
    model_pipelines = get_model_pipelines(preprocessor, random_state=42)

    results: List[ModelResult] = []
    for model_name, pipeline in model_pipelines.items():
        print(f"\nTraining: {model_name}")
        pipeline.fit(X_train, y_train)
        result = evaluate_model(model_name, pipeline, X_test, y_test)
        results.append(result)

        print(
            f"{model_name} -> "
            f"Acc: {result.accuracy:.3f} | "
            f"Prec: {result.precision:.3f} | "
            f"Rec: {result.recall:.3f} | "
            f"F1: {result.f1:.3f}"
        )

    # Convert to a table for charting
    results_df = pd.DataFrame(
        [
            {
                "model": r.model_name,
                "accuracy": r.accuracy,
                "precision": r.precision,
                "recall": r.recall,
                "f1": r.f1,
            }
            for r in results
        ]
    ).sort_values("f1", ascending=False)

    results_csv = OUTPUTS_DIR / "model_comparison_metrics.csv"
    results_df.to_csv(results_csv, index=False)

    # =============================
    # 4) Evaluation + plots
    # =============================
    # Accuracy comparison chart (all models)
    plot_accuracy_comparison(results_df, OUTPUTS_DIR / "accuracy_comparison.png")

    # Choose best model by F1-score (good for imbalanced failure detection)
    best_result = max(results, key=lambda r: r.f1)
    best_pipeline = best_result.pipeline

    print("\n============================")
    print("Best model selection (by F1-score)")
    print("============================")
    print(
        f"Best model: {best_result.model_name}\n"
        f"F1-score: {best_result.f1:.3f}\n"
        f"Accuracy: {best_result.accuracy:.3f} | Precision: {best_result.precision:.3f} | Recall: {best_result.recall:.3f}"
    )
    print(
        "Why F1? Because we care about both false alarms (low precision) "
        "and missed failures (low recall) for maintenance planning."
    )

    # Confusion matrix for best model
    plot_confusion_matrix_heatmap(
        best_result.confusion,
        best_result.model_name,
        OUTPUTS_DIR / "best_model_confusion_heatmap.png",
    )

    # Feature importance for the best model
    # Use a subset to keep permutation importance fast if needed.
    X_imp = X_test.copy()
    y_imp = y_test.copy()
    if len(X_imp) > 500:
        X_imp = X_imp.sample(500, random_state=42)
        y_imp = y_imp.loc[X_imp.index]

    feature_names, importances = get_feature_importances_for_best(
        best_pipeline=best_pipeline,
        preprocessor=preprocessor,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        X_for_importance=X_imp,
        y_for_importance=y_imp,
        top_n=18,
        seed=42,
    )
    plot_feature_importances(
        feature_names,
        importances,
        OUTPUTS_DIR / "best_model_feature_importance.png",
    )

    # Save best model + preprocessing pipeline together
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    print(f"\nSaved best model to: {BEST_MODEL_PATH}")
    print(f"Saved outputs to: {OUTPUTS_DIR}")

    # =============================
    # 5) Prediction system (demo)
    # =============================
    sample_input = X_test.iloc[[0]].copy()
    prob = predict_probability(best_pipeline, sample_input)
    pred = int(best_pipeline.predict(sample_input)[0])
    print("\nSample prediction demo (1 row from test set):")
    print(f"Predicted class: {pred} | Failure probability: {prob:.3f}")
    print("Finished.")


if __name__ == "__main__":
    main()

