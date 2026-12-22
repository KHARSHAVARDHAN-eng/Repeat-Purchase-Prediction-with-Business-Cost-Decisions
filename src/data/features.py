"""Leakage-safe cutoff-based feature engineering and repeat-purchase target labeling."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta

import numpy as np
import pandas as pd

from src.data.ingest import to_utc_timestamp, validate_transactions

TARGET_COLUMN: str = "has_repeat_purchase"

FEATURE_COLUMNS: tuple[str, ...] = (
    "recency_days",
    "tenure_days",
    "frequency",
    "monetary",
    "aov",
    "revenue_std",
    "avg_margin_rate",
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
)


def _compute_interpurchase_stats(history: pd.DataFrame) -> pd.DataFrame:
    """Compute per-customer inter-purchase interval statistics strictly from historical orders."""
    ordered = history.sort_values(
        by=["customer_id", "order_ts", "order_id"],
        ascending=True,
        kind="mergesort",
    )
    ordered_gaps = ordered.groupby("customer_id", sort=False)["order_ts"].diff()
    gap_days = ordered_gaps.dt.total_seconds() / 86400.0

    valid_mask = gap_days.notna()
    if not valid_mask.any():
        return pd.DataFrame(
            columns=[
                "interpurchase_mean_days",
                "interpurchase_std_days",
                "interpurchase_min_days",
                "interpurchase_max_days",
                "last_interpurchase_days",
            ]
        )

    gaps_df = pd.DataFrame(
        {
            "customer_id": ordered.loc[valid_mask, "customer_id"].values,
            "gap_days": gap_days.loc[valid_mask].values,
        }
    )
    grouped = gaps_df.groupby("customer_id", sort=False)["gap_days"]
    stats = pd.DataFrame(
        {
            "interpurchase_mean_days": grouped.mean(),
            "interpurchase_std_days": grouped.std(ddof=0),
            "interpurchase_min_days": grouped.min(),
            "interpurchase_max_days": grouped.max(),
            "last_interpurchase_days": grouped.last(),
        }
    )
    return stats


def build_feature_snapshot(
    transactions: pd.DataFrame,
    as_of_date: str | pd.Timestamp,
    *,
    horizon_days: int = 30,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build leakage-safe customer features as of `as_of_date` and optional repeat-purchase target.

    Leakage guarantees:
    - Features use ONLY orders with `order_ts <= as_of_date`.
    - Only customers with >= 1 order on or before `as_of_date` are included.
    - When `include_target=True`, `has_repeat_purchase` is 1 iff the customer places >= 1 order
      strictly after `as_of_date` and within `horizon_days`:
      `as_of_date < order_ts <= as_of_date + timedelta(days=horizon_days)`.
    """
    if horizon_days <= 0:
        raise ValueError("horizon_days must be a positive integer")

    tx = validate_transactions(transactions)
    as_of_ts = to_utc_timestamp(as_of_date)

    history = tx.loc[tx["order_ts"] <= as_of_ts].copy()
    output_cols = ["customer_id", "as_of_date", *FEATURE_COLUMNS]
    if include_target:
        output_cols.append(TARGET_COLUMN)

    if history.empty:
        return pd.DataFrame(columns=output_cols)

    history["margin_amount"] = history["revenue"] * history["margin_rate"]

    grouped = history.groupby("customer_id", sort=True)
    agg = pd.DataFrame(
        {
            "first_order_ts": grouped["order_ts"].min(),
            "last_order_ts": grouped["order_ts"].max(),
            "frequency": grouped["order_id"].count().astype(int),
            "monetary": grouped["revenue"].sum().astype(float),
            "aov": grouped["revenue"].mean().astype(float),
            "revenue_std": grouped["revenue"].std(ddof=0).fillna(0.0).astype(float),
            "avg_margin_rate": grouped["margin_rate"].mean().astype(float),
            "total_margin": grouped["margin_amount"].sum().astype(float),
        }
    )

    agg["recency_days"] = (as_of_ts - agg["last_order_ts"]).dt.total_seconds() / 86400.0
    agg["tenure_days"] = (as_of_ts - agg["first_order_ts"]).dt.total_seconds() / 86400.0

    # Trailing 30d and 90d activity windows (strictly <= as_of_ts)
    cutoff_30d = as_of_ts - timedelta(days=30)
    cutoff_90d = as_of_ts - timedelta(days=90)

    recent_30 = history.loc[history["order_ts"] > cutoff_30d]
    recent_90 = history.loc[history["order_ts"] > cutoff_90d]

    agg["orders_last_30d"] = (
        recent_30.groupby("customer_id")["order_id"].count().reindex(agg.index, fill_value=0).astype(int)
    )
    agg["orders_last_90d"] = (
        recent_90.groupby("customer_id")["order_id"].count().reindex(agg.index, fill_value=0).astype(int)
    )
    agg["revenue_last_90d"] = (
        recent_90.groupby("customer_id")["revenue"].sum().reindex(agg.index, fill_value=0.0).astype(float)
    )

    # Inter-purchase interval statistics (NaN for single-order customers)
    gap_stats = _compute_interpurchase_stats(history)
    agg = agg.join(gap_stats, how="left")

    mean_gap = agg["interpurchase_mean_days"]
    agg["recency_to_interpurchase_ratio"] = np.where(
        mean_gap.notna() & (mean_gap > 0.0),
        agg["recency_days"] / mean_gap,
        np.nan,
    )

    result = agg.loc[:, list(FEATURE_COLUMNS)].reset_index()
    result.insert(1, "as_of_date", as_of_ts)

    if include_target:
        horizon_end_ts = as_of_ts + timedelta(days=horizon_days)
        future_window = tx.loc[
            (tx["order_ts"] > as_of_ts) & (tx["order_ts"] <= horizon_end_ts),
            "customer_id",
        ]
        repeat_customers = set(future_window.unique())
        result[TARGET_COLUMN] = result["customer_id"].isin(repeat_customers).astype(int)

    return result.loc[:, output_cols]


def build_multi_cutoff_dataset(
    transactions: pd.DataFrame,
    as_of_dates: Iterable[str | pd.Timestamp],
    *,
    horizon_days: int = 30,
    include_target: bool = True,
) -> pd.DataFrame:
    """Stack leakage-safe feature snapshots across multiple chronological cutoff dates."""
    tx = validate_transactions(transactions)
    normalized_dates = sorted({to_utc_timestamp(d) for d in as_of_dates})
    if not normalized_dates:
        raise ValueError("as_of_dates must contain at least one cutoff date")

    frames = [
        build_feature_snapshot(
            tx,
            as_of_date=cutoff,
            horizon_days=horizon_days,
            include_target=include_target,
        )
        for cutoff in normalized_dates
    ]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return frames[0]

    combined = pd.concat(non_empty, ignore_index=True)
    combined = combined.sort_values(
        by=["as_of_date", "customer_id"],
        ascending=True,
        kind="mergesort",
    ).reset_index(drop=True)
    return combined
