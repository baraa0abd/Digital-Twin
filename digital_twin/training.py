"""Deterministic model training and held-out evaluation."""
import warnings
from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from pathlib import Path
from .assets import HEALTH_STATES, AssetSpec
from .data import load_asset_frame
from .config import FEATURE_COLUMNS, RANDOM_STATE, REVERSE_CLASS_MAPS, validate_asset

def train_random_forest(
    df: pd.DataFrame,
    asset_type: str,
    test_size: float = 0.2,
) -> tuple[RandomForestClassifier, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit a Random Forest classifier on 80% of the data (stratified when possible).
    Returns model, X_train, X_test, y_train, y_test.
    """
    validate_asset(asset_type)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if len(df) < 2:
        raise ValueError("Training requires at least two valid rows")
    features = FEATURE_COLUMNS[asset_type]
    X = df[features].values
    y = df["Target_Status"].values.astype(int)

    # Stratified split requires at least 2 samples per class.
    split_kwargs: dict[str, Any] = {
        "test_size": test_size,
        "random_state": RANDOM_STATE,
    }
    class_counts = pd.Series(y).value_counts()
    test_count = int(np.ceil(len(y) * test_size))
    train_count = len(y) - test_count
    if train_count < 1:
        raise ValueError("test_size leaves no training rows")
    if (class_counts >= 2).all() and min(test_count, train_count) >= len(class_counts):
        split_kwargs["stratify"] = y
    else:
        warnings.warn(
            f"[{asset_type}] Stratified split skipped - class counts or split size are too small. "
            "Using random_state=42 split instead.",
            UserWarning,
            stacklevel=2,
        )

    X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Step 4 - Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    asset_type: str,
) -> dict[str, Any]:
    """Print and return accuracy, confusion matrix, and classification report."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(REVERSE_CLASS_MAPS[asset_type]))
    target_names = [
        REVERSE_CLASS_MAPS[asset_type][code]
        for code in sorted(REVERSE_CLASS_MAPS[asset_type])
    ]
    report = classification_report(
        y_test, y_pred, labels=sorted(REVERSE_CLASS_MAPS[asset_type]), target_names=target_names, zero_division=0
    )

    display_name = asset_type.replace("_", " ").title()
    print("\n" + "=" * 72)
    print(f"  EVALUATION - {display_name}")
    print("=" * 72)
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nConfusion Matrix (rows = actual, cols = predicted):")
    print(f"Labels: {target_names}")
    print(cm)
    print("\nClassification Report:")
    print(report)

    return {
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# Prognostics: health classifier + RUL regressor per AssetSpec
# ---------------------------------------------------------------------------

@dataclass
class PrognosticModels:
    classifier: RandomForestClassifier
    rul_regressor: RandomForestRegressor | None


def split_frame(spec: AssetSpec, df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole runs when the spec has a group column, so time steps of one run never leak across."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if spec.group_column:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
        train_idx, test_idx = next(splitter.split(df, groups=df[spec.group_column]))
        return df.iloc[train_idx], df.iloc[test_idx]
    # ponytail: random stratified split for UCI cycles; chronological split if drift matters.
    return train_test_split(df, test_size=test_size, random_state=RANDOM_STATE, stratify=df["health"])


def load_split(spec: AssetSpec, data_dir: Path, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load an asset's data and return (train, test) using its leak-free strategy."""
    frame = load_asset_frame(spec, Path(data_dir) / spec.train_file)
    if spec.test_file:
        return frame, load_asset_frame(spec, Path(data_dir) / spec.test_file)
    return split_frame(spec, frame, test_size)


def fit_prognostics(
    spec: AssetSpec,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[PrognosticModels, dict[str, Any], tuple[np.ndarray, np.ndarray] | None]:
    """Train on train_df, score on test_df. Returns models, JSON-safe metrics, and (rul_true, rul_pred)."""
    features = list(spec.features)
    classifier = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)
    classifier.fit(train_df[features], train_df["health"])
    y_pred = classifier.predict(test_df[features])
    codes = sorted(HEALTH_STATES)
    metrics: dict[str, Any] = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "accuracy": float(accuracy_score(test_df["health"], y_pred)),
        "macro_f1": float(f1_score(test_df["health"], y_pred, labels=codes, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(test_df["health"], y_pred, labels=codes).tolist(),
        "classification_report": classification_report(
            test_df["health"], y_pred, labels=codes, target_names=list(HEALTH_STATES.values()), zero_division=0
        ),
    }

    regressor, rul_eval = None, None
    if spec.rul_column:
        train_rul = train_df.dropna(subset=[spec.rul_column])
        test_rul = test_df.dropna(subset=[spec.rul_column])
        regressor = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
        regressor.fit(train_rul[features], train_rul[spec.rul_column])
        truth = test_rul[spec.rul_column].to_numpy()
        pred = regressor.predict(test_rul[features])
        metrics["rul"] = {
            "rows": len(test_rul),
            "mae_min": float(mean_absolute_error(truth, pred)),
            "rmse_min": float(np.sqrt(mean_squared_error(truth, pred))),
            "r2": float(r2_score(truth, pred)),
        }
        rul_eval = (truth, pred)
    return PrognosticModels(classifier, regressor), metrics, rul_eval
