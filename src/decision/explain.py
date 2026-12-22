"""SHAP TreeExplainer global feature importance and per-customer reason codes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV

from src.data.features import FEATURE_COLUMNS


def extract_tree_estimator(estimator: BaseEstimator) -> BaseEstimator:
    """Extract an underlying tree model from a calibrated wrapper if necessary."""
    if isinstance(estimator, CalibratedClassifierCV):
        calibrated_list = getattr(estimator, "calibrated_classifiers_", None)
        if not calibrated_list:
            raise ValueError("CalibratedClassifierCV must be fitted before extracting tree model")
        return calibrated_list[0].estimator
    return estimator


@dataclass(frozen=True)
class ShapExplanationResult:
    """Computed positive-class SHAP matrix and base values aligned to feature rows."""

    shap_values: np.ndarray
    base_values: np.ndarray
    feature_names: tuple[str, ...]
    features_df: pd.DataFrame
    row_indices: np.ndarray


def _extract_positive_class_arrays(
    explanation: shap.Explanation,
    n_rows: int,
    n_features: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP Explanation values & base_values to positive-class 2D/1D arrays."""
    raw_vals = np.asarray(explanation.values, dtype=float)
    if raw_vals.ndim == 3 and raw_vals.shape[-1] == 2:
        shap_2d = raw_vals[:, :, 1]
    elif raw_vals.ndim == 2 and raw_vals.shape == (n_rows, n_features):
        shap_2d = raw_vals
    else:
        raise ValueError(
            f"Unexpected SHAP values shape {raw_vals.shape}; expected ({n_rows}, {n_features}) "
            f"or ({n_rows}, {n_features}, 2)"
        )

    raw_base = np.asarray(explanation.base_values, dtype=float)
    if raw_base.ndim == 0:
        base_1d = np.full(n_rows, float(raw_base), dtype=float)
    elif raw_base.ndim == 1 and len(raw_base) == n_rows:
        base_1d = raw_base
    elif raw_base.ndim == 2 and raw_base.shape == (n_rows, 2):
        base_1d = raw_base[:, 1]
    elif raw_base.ndim == 1 and len(raw_base) == 2:
        base_1d = np.full(n_rows, float(raw_base[1]), dtype=float)
    else:
        base_1d = np.full(n_rows, float(np.ravel(raw_base)[-1]), dtype=float)

    return shap_2d, base_1d


def compute_shap_explanations(
    model: BaseEstimator,
    X: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    max_samples: int | None = None,
    seed: int = 42,
) -> ShapExplanationResult:
    """Compute SHAP values with TreeExplainer on a tree model (or unwrapped calibrated model)."""
    if X.empty:
        raise ValueError("Input feature DataFrame X must be non-empty")

    cols = list(feature_columns)
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError(f"Input DataFrame missing required feature columns: {missing}")

    if max_samples is not None and max_samples < len(X):
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(X), size=max_samples, replace=False))
        X_sub = X.iloc[chosen].loc[:, cols].reset_index(drop=True)
        row_indices = chosen
    else:
        X_sub = X.loc[:, cols].reset_index(drop=True)
        row_indices = np.arange(len(X))

    tree_model = extract_tree_estimator(model)
    explainer = shap.TreeExplainer(tree_model)
    explanation = explainer(X_sub)

    shap_2d, base_1d = _extract_positive_class_arrays(
        explanation,
        n_rows=len(X_sub),
        n_features=len(cols),
    )

    return ShapExplanationResult(
        shap_values=shap_2d,
        base_values=base_1d,
        feature_names=tuple(cols),
        features_df=X_sub,
        row_indices=row_indices,
    )


def get_global_feature_importance(shap_result: ShapExplanationResult) -> pd.DataFrame:
    """Return global SHAP feature importance ranked by mean absolute SHAP impact."""
    mean_abs = np.mean(np.abs(shap_result.shap_values), axis=0)
    mean_signed = np.mean(shap_result.shap_values, axis=0)
    std_signed = np.std(shap_result.shap_values, axis=0)
    total_abs = float(np.sum(mean_abs))
    share = mean_abs / total_abs if total_abs > 0.0 else np.zeros_like(mean_abs)

    df = pd.DataFrame(
        {
            "feature": list(shap_result.feature_names),
            "mean_abs_shap": mean_abs.astype(float),
            "mean_shap": mean_signed.astype(float),
            "std_shap": std_signed.astype(float),
            "importance_share": share.astype(float),
        }
    )
    df = df.sort_values(by="mean_abs_shap", ascending=False, kind="mergesort").reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1, dtype=int))
    return df


def _reason_direction(impact: float, tol: float = 1e-12) -> str:
    if impact > tol:
        return "increases_repeat_prob"
    if impact < -tol:
        return "decreases_repeat_prob"
    return "neutral"


def _json_safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def get_customer_reason_codes(
    shap_result: ShapExplanationResult,
    *,
    customer_ids: Sequence[str] | None = None,
    predicted_probs: Sequence[float] | np.ndarray | None = None,
    row_positions: Sequence[int] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return JSON-safe top-k SHAP reason codes (feature, value, shap_impact, direction) per customer."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    n_rows, n_features = shap_result.shap_values.shape
    k = min(top_k, n_features)

    if customer_ids is not None and len(customer_ids) != n_rows:
        raise ValueError("customer_ids length must match shap_result row count")
    if predicted_probs is not None and len(predicted_probs) != n_rows:
        raise ValueError("predicted_probs length must match shap_result row count")

    positions = list(range(n_rows)) if row_positions is None else list(row_positions)
    explanations: list[dict[str, Any]] = []

    for pos in positions:
        if pos < 0 or pos >= n_rows:
            raise IndexError(f"Row position {pos} out of range for {n_rows} explained rows")

        row_shap = shap_result.shap_values[pos]
        row_vals = shap_result.features_df.iloc[pos]
        top_idx = np.argsort(-np.abs(row_shap), kind="mergesort")[:k]

        reasons: list[dict[str, Any]] = []
        for feat_idx in top_idx:
            feat_name = shap_result.feature_names[int(feat_idx)]
            impact = float(row_shap[int(feat_idx)])
            reasons.append(
                {
                    "feature": feat_name,
                    "value": _json_safe_float(row_vals[feat_name]),
                    "shap_impact": impact,
                    "abs_shap_impact": abs(impact),
                    "direction": _reason_direction(impact),
                }
            )

        explanations.append(
            {
                "customer_id": str(customer_ids[pos]) if customer_ids is not None else f"row_{pos}",
                "predicted_prob": (
                    float(predicted_probs[pos]) if predicted_probs is not None else None
                ),
                "base_value": float(shap_result.base_values[pos]),
                "reasons": reasons,
            }
        )

    return explanations
