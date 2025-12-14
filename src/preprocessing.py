# src/preprocessing.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DEFAULT_FEATURE_COLS: List[str] = [
    "Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"
]

RISKLEVEL_TO_BINARY = {
    "low risk": 0,
    "mid risk": 1,
    "high risk": 1,
}


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class ScaledSplitData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    feature_names: List[str]


def validate_columns(df: pd.DataFrame, feature_cols: Iterable[str], target_col: str) -> None:
    missing = [c for c in list(feature_cols) + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def make_binary_target(
    df: pd.DataFrame,
    risk_col: str = "RiskLevel",
    out_col: str = "RiskBinary",
    mapping: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Creates a binary target column:
      low risk -> 0
      mid/high -> 1
    Returns a copy of df with the new column.
    """
    mapping = mapping or RISKLEVEL_TO_BINARY
    if risk_col not in df.columns:
        raise ValueError(f"Column '{risk_col}' not found in df.")

    out = df.copy()
    # Normalize text labels a bit (defensive)
    labels = out[risk_col].astype(str).str.strip().str.lower()
    out[out_col] = labels.map(mapping)

    if out[out_col].isna().any():
        bad = sorted(out.loc[out[out_col].isna(), risk_col].unique().tolist())
        raise ValueError(
            f"Unmapped labels found in '{risk_col}': {bad}. "
            f"Update mapping to include them."
        )
    out[out_col] = out[out_col].astype(int)
    return out


def basic_cleaning(
    df: pd.DataFrame,
    feature_cols: Optional[Iterable[str]] = None,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Minimal cleaning:
    - keeps only relevant columns (features + RiskLevel)
    - drops duplicates (optional)
    - drops rows with missing values in required columns
    """
    feature_cols = list(feature_cols) if feature_cols is not None else DEFAULT_FEATURE_COLS
    required = feature_cols + ["RiskLevel"]

    for c in required:
        if c not in df.columns:
            raise ValueError(f"Expected column '{c}' not found.")

    out = df[required].copy()
    if drop_duplicates:
        out = out.drop_duplicates()

    out = out.dropna(subset=required)

    # Ensure numeric features
    for c in feature_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=feature_cols)
    return out


def split_xy(
    df: pd.DataFrame,
    feature_cols: Optional[Iterable[str]] = None,
    target_col: str = "RiskBinary",
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> SplitData:
    """
    Produces train/test split with optional stratification.
    """
    feature_cols = list(feature_cols) if feature_cols is not None else DEFAULT_FEATURE_COLS
    validate_columns(df, feature_cols, target_col)

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=strat
    )
    return SplitData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def scale_split(split: SplitData) -> ScaledSplitData:
    """
    Fits a StandardScaler on X_train and transforms both X_train and X_test.
    Returns numpy arrays (best for scikit-learn) plus scaler and feature names.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(split.X_train.values)
    X_test_scaled = scaler.transform(split.X_test.values)

    return ScaledSplitData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=split.y_train.values,
        y_test=split.y_test.values,
        scaler=scaler,
        feature_names=list(split.X_train.columns),
    )
