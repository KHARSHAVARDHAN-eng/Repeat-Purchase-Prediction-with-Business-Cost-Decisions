"""Drift monitoring (PSI, KS test, mean shift) and segment-level profit/performance slicing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.features import FEATURE_COLUMNS
from src.decision.cost_engine import CostMatrix, evaluate_policy_at_threshold

PSI_MODERATE_THRESHOLD: float = 0.10
PSI_SIGNIFICANT_THRESHOLD: float = 0.25


def classify_psi_status(psi: float) -> str:
    """Classify PSI value into standard monitoring bands."""
    if psi >= PSI_SIGNIFICANT_THRESHOLD:
        return "significant_drift"
    if psi >= PSI_MODERATE_THRESHOLD:
        return "moderate_drift"
    return "stable"


def compute_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bin boundaries."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    ref_arr = np.asarray(reference, dtype=float)
    cur_arr = np.asarray(current, dtype=float)
    ref_clean = ref_arr[np.isfinite(ref_arr)]
    cur_clean = cur_arr[np.isfinite(cur_arr)]

    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0

    # Quantile edges from reference with open outer tails so out-of-range shifts are captured
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    interior = np.unique(np.quantile(ref_clean, quantiles))
    if len(interior) == 0:
        return 0.0

    bin_edges = np.concatenate(([-np.inf], interior, [np.inf]))
    ref_counts, _ = np.histogram(ref_clean, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_clean, bins=bin_edges)

    ref_props = ref_counts / float(len(ref_clean))
    cur_props = cur_counts / float(len(cur_clean))

    # Avoid log(0) while preserving exact PSI == 0.0 when distributions match identically
    ref_safe = np.where(ref_props == 0.0, eps, ref_props)
    cur_safe = np.where(cur_props == 0.0, eps, cur_props)

    psi = float(np.sum((cur_safe - ref_safe) * np.log(cur_safe / ref_safe)))
    return max(0.0, psi)


def compute_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    n_bins: int = 10,
    ks_alpha: float = 0.01,
) -> pd.DataFrame:
    """Compute PSI, two-sample KS test, mean shift, and missing-rate shift per feature."""
    rows: list[dict[str, Any]] = []
    for col in feature_columns:
        if col not in reference_df.columns or col not in current_df.columns:
            raise ValueError(f"Feature {col!r} must exist in both reference_df and current_df")

        ref_raw = reference_df[col].to_numpy(dtype=float)
        cur_raw = current_df[col].to_numpy(dtype=float)

        ref_missing = float(np.mean(~np.isfinite(ref_raw))) if len(ref_raw) else 0.0
        cur_missing = float(np.mean(~np.isfinite(cur_raw))) if len(cur_raw) else 0.0

        ref_clean = ref_raw[np.isfinite(ref_raw)]
        cur_clean = cur_raw[np.isfinite(cur_raw)]

        if len(ref_clean) > 0 and len(cur_clean) > 0:
            psi = compute_psi(ref_clean, cur_clean, n_bins=n_bins)
            ks_res = ks_2samp(ref_clean, cur_clean)
            ks_stat = float(ks_res.statistic)
            ks_pvalue = float(ks_res.pvalue)
            ref_mean = float(np.mean(ref_clean))
            cur_mean = float(np.mean(cur_clean))
            ref_std = float(np.std(ref_clean))
            mean_shift = cur_mean - ref_mean
            smd = float(mean_shift / ref_std) if ref_std > 0.0 else 0.0
        else:
            psi = 0.0
            ks_stat = 0.0
            ks_pvalue = 1.0
            ref_mean = float("nan")
            cur_mean = float("nan")
            mean_shift = 0.0
            smd = 0.0

        rows.append(
            {
                "feature": col,
                "psi": psi,
                "psi_status": classify_psi_status(psi),
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pvalue,
                "ks_drift_flag": bool(ks_pvalue < ks_alpha),
                "ref_mean": ref_mean,
                "cur_mean": cur_mean,
                "mean_shift": mean_shift,
                "standardized_mean_shift": smd,
                "ref_missing_rate": ref_missing,
                "cur_missing_rate": cur_missing,
                "missing_rate_shift": cur_missing - ref_missing,
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["psi", "ks_stat"], ascending=False, kind="mergesort"
    ).reset_index(drop=True)


def compute_score_drift(
    reference_probs: np.ndarray | pd.Series,
    current_probs: np.ndarray | pd.Series,
    *,
    reference_labels: np.ndarray | pd.Series | None = None,
    current_labels: np.ndarray | pd.Series | None = None,
    n_bins: int = 10,
    ks_alpha: float = 0.01,
) -> dict[str, Any]:
    """Compute prediction-score PSI/KS/mean-shift drift and optional outcome positive-rate shift."""
    ref_p = np.asarray(reference_probs, dtype=float)
    cur_p = np.asarray(current_probs, dtype=float)
    if len(ref_p) == 0 or len(cur_p) == 0:
        raise ValueError("reference_probs and current_probs must be non-empty")

    psi = compute_psi(ref_p, cur_p, n_bins=n_bins)
    ks_res = ks_2samp(ref_p, cur_p)

    summary: dict[str, Any] = {
        "psi": psi,
        "psi_status": classify_psi_status(psi),
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "ks_drift_flag": bool(ks_res.pvalue < ks_alpha),
        "ref_mean_score": float(np.mean(ref_p)),
        "cur_mean_score": float(np.mean(cur_p)),
        "mean_score_shift": float(np.mean(cur_p) - np.mean(ref_p)),
        "ref_p90_score": float(np.quantile(ref_p, 0.90)),
        "cur_p90_score": float(np.quantile(cur_p, 0.90)),
    }

    if reference_labels is not None and current_labels is not None:
        ref_y = np.asarray(reference_labels, dtype=float)
        cur_y = np.asarray(current_labels, dtype=float)
        ref_pos = float(np.mean(ref_y))
        cur_pos = float(np.mean(cur_y))
        summary["ref_positive_rate"] = ref_pos
        summary["cur_positive_rate"] = cur_pos
        summary["positive_rate_shift"] = cur_pos - ref_pos
        summary["ref_calibration_gap"] = ref_pos - summary["ref_mean_score"]
        summary["cur_calibration_gap"] = cur_pos - summary["cur_mean_score"]

    return summary


def assign_recency_tiers(recency_days: pd.Series) -> pd.Series:
    """Bucket recency_days into interpretable lifecycle tiers."""
    bins = [-np.inf, 30.0, 90.0, 180.0, np.inf]
    labels = ["0-30d (Active)", "31-90d (Warm)", "91-180d (Cooling)", "180d+ (Dormant)"]
    return pd.cut(recency_days.astype(float), bins=bins, labels=labels, right=True).astype(str)


def assign_monetary_tiers(
    monetary: pd.Series,
    *,
    reference_monetary: pd.Series | None = None,
) -> pd.Series:
    """Bucket customer monetary spend into 4 tiers anchored on reference quartiles."""
    ref_vals = (reference_monetary if reference_monetary is not None else monetary).to_numpy(
        dtype=float
    )
    q25, q50, q75 = np.quantile(ref_vals[np.isfinite(ref_vals)], [0.25, 0.50, 0.75])
    # Guard against degenerate ties in tiny synthetic datasets
    edges = np.unique([-np.inf, q25, q50, q75, np.inf])
    n_tiers = len(edges) - 1
    default_labels = ["Q1 (Low)", "Q2 (Mid-Low)", "Q3 (Mid-High)", "Q4 (High)"]
    labels = default_labels[:n_tiers]
    return pd.cut(monetary.astype(float), bins=edges, labels=labels, right=True).astype(str)


def compute_segment_slices(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    cost_matrix: CostMatrix,
    threshold: float,
    *,
    reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Slice performance, calibration gap, and business profit across recency and monetary tiers."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    margin = cost_matrix.compute_expected_margin(df)

    if not (len(df) == len(y) == len(p)):
        raise ValueError("df, y_true, and y_prob must have matching lengths")

    tier_frames: list[tuple[str, pd.Series, list[str]]] = [
        (
            "recency_tier",
            assign_recency_tiers(df["recency_days"]),
            ["0-30d (Active)", "31-90d (Warm)", "91-180d (Cooling)", "180d+ (Dormant)"],
        ),
        (
            "monetary_tier",
            assign_monetary_tiers(
                df["monetary"],
                reference_monetary=reference_df["monetary"] if reference_df is not None else None,
            ),
            ["Q1 (Low)", "Q2 (Mid-Low)", "Q3 (Mid-High)", "Q4 (High)"],
        ),
    ]

    total_n = float(len(df))
    rows: list[dict[str, Any]] = []

    for dim_name, series, ordered_labels in tier_frames:
        present = [lbl for lbl in ordered_labels if (series == lbl).any()]
        for seg in present:
            mask = (series == seg).to_numpy()
            y_seg = y[mask]
            p_seg = p[mask]
            m_seg = margin[mask]

            profit_stats = evaluate_policy_at_threshold(
                y_seg, p_seg, m_seg, cost_matrix, threshold=threshold
            )
            has_both_classes = len(np.unique(y_seg)) == 2
            pr_auc = float(average_precision_score(y_seg, p_seg)) if has_both_classes else None
            roc_auc = float(roc_auc_score(y_seg, p_seg)) if has_both_classes else None
            actual_rate = float(np.mean(y_seg))
            mean_pred = float(np.mean(p_seg))

            rows.append(
                {
                    "slice_dimension": dim_name,
                    "segment": seg,
                    "n_customers": int(len(y_seg)),
                    "customer_share": float(len(y_seg) / total_n),
                    "actual_repeat_rate": actual_rate,
                    "mean_pred_prob": mean_pred,
                    "calibration_gap": actual_rate - mean_pred,
                    "targeted_count": profit_stats["targeted_count"],
                    "targeted_rate": profit_stats["targeted_rate"],
                    "precision": profit_stats["precision"],
                    "net_profit": profit_stats["net_profit"],
                    "profit_per_customer": profit_stats["profit_per_customer"],
                    "roi": profit_stats["roi"],
                    "pr_auc": pr_auc,
                    "roc_auc": roc_auc,
                }
            )

    return pd.DataFrame(rows)
