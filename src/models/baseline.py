"""Phase 1 baseline models (Recency/RFM rule and LogisticRegression) and evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import inspect

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.splits import ChronologicalSplits

_EPS: float = 1e-6

LOG1P_FEATURES: frozenset[str] = frozenset(
    {
        "recency_days",
        "tenure_days",
        "frequency",
        "monetary",
        "aov",
        "revenue_std",
        "total_margin",
        "orders_last_30d",
        "orders_last_90d",
        "revenue_last_90d",
        "interpurchase_mean_days",
        "interpurchase_std_days",
        "interpurchase_min_days",
        "interpurchase_max_days",
        "last_interpurchase_days",
        "recency_to_interpurchase_ratio",
    }
)


def _safe_log1p(values: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Apply log1p to non-negative values while preserving NaNs cleanly."""
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid = ~np.isnan(arr)
    out[valid] = np.log1p(np.maximum(arr[valid], 0.0))
    return out


def compute_lift_at_top_fraction(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    top_frac: float = 0.10,
) -> float:
    """Compute lift in the top `top_frac` of predicted probabilities vs overall base rate."""
    if not (0.0 < top_frac <= 1.0):
        raise ValueError("top_frac must be in (0.0, 1.0]")

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and y_prob must be non-empty arrays of equal length")

    base_rate = float(np.mean(y))
    if base_rate == 0.0:
        return 0.0

    k = max(1, int(np.ceil(len(y) * top_frac)))
    order = np.argsort(-p, kind="mergesort")
    top_rate = float(np.mean(y[order[:k]]))
    return top_rate / base_rate


def evaluate_binary_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute ranking, lift, and calibration-readiness metrics for binary probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)

    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and y_prob must be non-empty arrays of equal length")
    if not np.isfinite(p).all():
        raise ValueError("y_prob must contain only finite values")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("y_prob values must lie within [0.0, 1.0]")
    if len(np.unique(y)) < 2:
        raise ValueError("y_true must contain both positive and negative classes for ROC/PR evaluation")

    p_clipped = np.clip(p, _EPS, 1.0 - _EPS)
    return {
        "base_rate": float(np.mean(y)),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "lift_at_10pct": float(compute_lift_at_top_fraction(y, p, top_frac=0.10)),
        "lift_at_20pct": float(compute_lift_at_top_fraction(y, p, top_frac=0.20)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p_clipped)),
    }


class RFMRuleBaseline(ClassifierMixin, BaseEstimator):
    """Interpretable Recency/RFM percentile-rule baseline with smoothed empirical probabilities.

    During `fit`, computes empirical reference distributions for recency (inverted),
    frequency, and monetary values strictly on training data, combines them into a weighted
    RFM score in [0, 1], and maps score quantiles to Laplace-smoothed empirical repeat rates.
    """

    REQUIRED_RFM_COLUMNS: tuple[str, ...] = ("recency_days", "frequency", "monetary")

    def __init__(
        self,
        recency_weight: float = 0.55,
        frequency_weight: float = 0.30,
        monetary_weight: float = 0.15,
        n_bins: int = 20,
        smoothing_alpha: float = 10.0,
    ) -> None:
        self.recency_weight = recency_weight
        self.frequency_weight = frequency_weight
        self.monetary_weight = monetary_weight
        self.n_bins = n_bins
        self.smoothing_alpha = smoothing_alpha

    def _validate_rfm_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RFMRuleBaseline requires a pandas DataFrame with RFM columns")
        missing = [c for c in self.REQUIRED_RFM_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing required RFM columns: {missing}")
        return X

    def score_rfm(self, X: pd.DataFrame) -> np.ndarray:
        """Compute continuous weighted RFM rule score in [0, 1] using fitted training references."""
        df = self._validate_rfm_frame(X)

        recency = df["recency_days"].to_numpy(dtype=float)
        frequency = df["frequency"].to_numpy(dtype=float)
        monetary = df["monetary"].to_numpy(dtype=float)

        # Lower recency_days indicates a more recent buyer -> higher score
        r_rank = 1.0 - (
            np.searchsorted(self._recency_ref_, recency, side="left") / len(self._recency_ref_)
        )
        f_rank = np.searchsorted(self._frequency_ref_, frequency, side="right") / len(
            self._frequency_ref_
        )
        m_rank = np.searchsorted(self._monetary_ref_, monetary, side="right") / len(
            self._monetary_ref_
        )

        total_w = self.recency_weight + self.frequency_weight + self.monetary_weight
        if total_w <= 0.0:
            raise ValueError("Sum of RFM weights must be positive")

        score = (
            self.recency_weight * r_rank
            + self.frequency_weight * f_rank
            + self.monetary_weight * m_rank
        ) / total_w
        return np.clip(score, 0.0, 1.0)

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> RFMRuleBaseline:
        df = self._validate_rfm_frame(X)
        y_arr = np.asarray(y, dtype=int)
        if len(df) == 0 or len(df) != len(y_arr):
            raise ValueError("X and y must be non-empty and have matching row counts")
        if self.n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        if self.smoothing_alpha < 0.0:
            raise ValueError("smoothing_alpha must be non-negative")

        unique_classes = np.unique(y_arr)
        if not np.array_equal(unique_classes, np.array([0, 1])):
            raise ValueError(f"Expected binary target classes [0, 1], got {unique_classes.tolist()}")

        self.classes_ = unique_classes
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)

        self._recency_ref_ = np.sort(df["recency_days"].to_numpy(dtype=float))
        self._frequency_ref_ = np.sort(df["frequency"].to_numpy(dtype=float))
        self._monetary_ref_ = np.sort(df["monetary"].to_numpy(dtype=float))

        train_scores = self.score_rfm(df)
        self._base_rate_ = float(np.mean(y_arr))

        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        interior_edges = np.unique(np.quantile(train_scores, quantiles))
        self._bin_edges_ = interior_edges

        bin_ids = np.digitize(train_scores, self._bin_edges_, right=False)
        n_effective_bins = len(self._bin_edges_) + 1
        bin_probs = np.empty(n_effective_bins, dtype=float)
        for b in range(n_effective_bins):
            mask = bin_ids == b
            count = int(np.sum(mask))
            positives = float(np.sum(y_arr[mask])) if count > 0 else 0.0
            prob = (positives + self.smoothing_alpha * self._base_rate_) / (
                count + self.smoothing_alpha
            )
            bin_probs[b] = float(np.clip(prob, _EPS, 1.0 - _EPS))

        self._bin_probs_ = bin_probs
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = self.score_rfm(X)
        bin_ids = np.digitize(scores, self._bin_edges_, right=False)
        pos_prob = np.clip(self._bin_probs_[bin_ids], _EPS, 1.0 - _EPS)
        return np.column_stack([1.0 - pos_prob, pos_prob])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_logistic_baseline_pipeline(
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    alpha: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """Build a scikit-learn LogisticRegression baseline pipeline for repeat-purchase prediction."""
    cols = list(feature_columns)
    if not cols:
        raise ValueError("feature_columns must be non-empty")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")

    log_cols = [c for c in cols if c in LOG1P_FEATURES]
    raw_cols = [c for c in cols if c not in LOG1P_FEATURES]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if log_cols:
        log_pipe = Pipeline(
            steps=[
                ("log1p", FunctionTransformer(_safe_log1p, validate=False)),
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_numeric", log_pipe, log_cols))

    if raw_cols:
        raw_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("raw_numeric", raw_pipe, raw_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    reg_kwargs = {"alpha": alpha} if "alpha" in lr_params else {"C": 1.0 / alpha}

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    **reg_kwargs,
                    max_iter=max_iter,
                    random_state=random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )


@dataclass(frozen=True)
class BaselineEvaluation:
    """Fitted baseline estimator, probabilities, and split-level evaluation metrics."""

    model_name: str
    estimator: BaseEstimator
    train_metrics: dict[str, float]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    val_probabilities: np.ndarray
    test_probabilities: np.ndarray


def fit_and_evaluate_baselines(
    splits: ChronologicalSplits,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    random_state: int = 42,
) -> dict[str, BaselineEvaluation]:
    """Fit RFM rule and LogisticRegression baselines strictly on train and evaluate on val/test."""
    cols = list(feature_columns)
    X_train = splits.train.loc[:, cols]
    y_train = splits.train[TARGET_COLUMN].to_numpy(dtype=int)

    X_val = splits.val.loc[:, cols]
    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=int)

    X_test = splits.test.loc[:, cols]
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)

    candidates: list[tuple[str, BaseEstimator]] = [
        ("rfm_rule", RFMRuleBaseline()),
        (
            "logistic_regression",
            build_logistic_baseline_pipeline(feature_columns=cols, random_state=random_state),
        ),
    ]

    results: dict[str, BaselineEvaluation] = {}
    for name, estimator in candidates:
        estimator.fit(X_train, y_train)
        train_probs = estimator.predict_proba(X_train)[:, 1]
        val_probs = estimator.predict_proba(X_val)[:, 1]
        test_probs = estimator.predict_proba(X_test)[:, 1]

        results[name] = BaselineEvaluation(
            model_name=name,
            estimator=estimator,
            train_metrics=evaluate_binary_predictions(y_train, train_probs),
            val_metrics=evaluate_binary_predictions(y_val, val_probs),
            test_metrics=evaluate_binary_predictions(y_test, test_probs),
            val_probabilities=val_probs,
            test_probabilities=test_probs,
        )

    return results
