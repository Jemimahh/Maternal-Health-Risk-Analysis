from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    avg_precision: float


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Metrics:
    """
    Computes core metrics. If y_proba is missing, ROC/AUPRC will be NaN.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    roc = float("nan")
    ap = float("nan")
    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        roc = roc_auc_score(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)

    return Metrics(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc,
        avg_precision=ap,
    )


def metrics_to_df(metrics_by_model: Dict[str, Metrics]) -> pd.DataFrame:
    rows = []
    for name, m in metrics_by_model.items():
        rows.append({
            "model": name,
            "accuracy": m.accuracy,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "roc_auc": m.roc_auc,
            "avg_precision": m.avg_precision,
        })
    return pd.DataFrame(rows).sort_values(by="roc_auc", ascending=False)


def confusion_matrix_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred)
    return pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str = "ROC Curve",
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.show()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str = "Precision-Recall Curve",
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    plt.figure()
    plt.plot(recall, precision, label=f"AP={ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.show()


def feature_importance_table(
    model: BaseEstimator,
    feature_names: List[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Works for:
    - LogisticRegression: uses coefficients
    - RandomForestClassifier: uses feature_importances_
    Returns a sorted DataFrame (descending by absolute effect/importance).
    """
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_).ravel()
        df = pd.DataFrame({
            "feature": feature_names,
            "value": coef,
            "abs_value": np.abs(coef),
            "type": "coefficient",
        }).sort_values("abs_value", ascending=False)
        return df.head(top_n).drop(columns=["abs_value"])

    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_).ravel()
        df = pd.DataFrame({
            "feature": feature_names,
            "value": imp,
            "type": "importance",
        }).sort_values("value", ascending=False)
        return df.head(top_n)

    raise ValueError("Model does not expose coefficients or feature_importances_.")


def plot_feature_importance(
    importance_df: pd.DataFrame,
    title: str = "Feature Importance",
) -> None:
    """
    Expects a df with columns: feature, value
    """
    df = importance_df.copy()
    df = df.sort_values("value", ascending=True)  # horizontal bar, smallest at bottom

    plt.figure()
    plt.barh(df["feature"], df["value"])
    plt.title(title)
    plt.xlabel("Importance / Coefficient")
    plt.ylabel("Feature")
    plt.show()
