"""Chronological rolling/cutoff train/val/test split generation with horizon embargo."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from src.data.features import build_multi_cutoff_dataset
from src.data.ingest import to_utc_timestamp, validate_transactions


@dataclass(frozen=True)
class SplitCutoffs:
    """Ordered cutoff timestamps for train, validation, and test splits."""

    train: tuple[pd.Timestamp, ...]
    val: tuple[pd.Timestamp, ...]
    test: tuple[pd.Timestamp, ...]
    horizon_days: int


@dataclass(frozen=True)
class ChronologicalSplits:
    """Leakage-safe chronological feature/target splits and their cutoff schedule."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    cutoffs: SplitCutoffs


def validate_split_cutoffs(
    cutoffs: SplitCutoffs,
    *,
    max_order_ts: pd.Timestamp | None = None,
) -> None:
    """Enforce strict chronological ordering and horizon-embargo separation across splits."""
    if cutoffs.horizon_days <= 0:
        raise ValueError("horizon_days must be positive")
    if not cutoffs.train or not cutoffs.val or not cutoffs.test:
        raise ValueError("train, val, and test cutoffs must each be non-empty")

    for name, dates in (("train", cutoffs.train), ("val", cutoffs.val), ("test", cutoffs.test)):
        if list(dates) != sorted(dates):
            raise ValueError(f"{name} cutoffs must be sorted in ascending chronological order")
        if len(set(dates)) != len(dates):
            raise ValueError(f"{name} cutoffs must not contain duplicates")

    horizon = timedelta(days=cutoffs.horizon_days)

    if cutoffs.train[-1] + horizon > cutoffs.val[0]:
        raise ValueError(
            "Leakage violation: latest train target horizon overlaps earliest val cutoff "
            f"({cutoffs.train[-1]} + {cutoffs.horizon_days}d > {cutoffs.val[0]})"
        )
    if cutoffs.val[-1] + horizon > cutoffs.test[0]:
        raise ValueError(
            "Leakage violation: latest val target horizon overlaps earliest test cutoff "
            f"({cutoffs.val[-1]} + {cutoffs.horizon_days}d > {cutoffs.test[0]})"
        )

    if max_order_ts is not None:
        observed_end = to_utc_timestamp(max_order_ts)
        if cutoffs.test[-1] + horizon > observed_end:
            raise ValueError(
                "Right-censoring violation: latest test cutoff lacks a full horizon window "
                f"({cutoffs.test[-1]} + {cutoffs.horizon_days}d > {observed_end})"
            )


def generate_rolling_cutoffs(
    transactions: pd.DataFrame,
    *,
    horizon_days: int = 30,
    step_days: int | None = None,
    min_history_days: int = 90,
    n_val_cutoffs: int = 2,
    n_test_cutoffs: int = 2,
) -> SplitCutoffs:
    """Generate rolling chronological train/val/test cutoffs with full horizon embargo.

    Boundary guarantees:
    - `max(train) + horizon_days <= min(val)`
    - `max(val) + horizon_days <= min(test)`
    - `max(test) + horizon_days <= max(order_ts)`
    - `min(train) >= min(order_ts) + min_history_days`
    """
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")
    if min_history_days < 0:
        raise ValueError("min_history_days must be non-negative")
    if n_val_cutoffs <= 0 or n_test_cutoffs <= 0:
        raise ValueError("n_val_cutoffs and n_test_cutoffs must be positive")

    step = horizon_days if step_days is None else step_days
    if step <= 0:
        raise ValueError("step_days must be positive")

    tx = validate_transactions(transactions)
    if tx.empty:
        raise ValueError("Cannot generate split cutoffs from empty transactions")

    min_ts = tx["order_ts"].min()
    max_ts = tx["order_ts"].max()

    horizon_delta = timedelta(days=horizon_days)
    step_delta = timedelta(days=step)
    embargo_delta = timedelta(days=max(horizon_days, step))

    latest_test = max_ts - horizon_delta
    test_cutoffs = tuple(
        sorted(latest_test - i * step_delta for i in range(n_test_cutoffs))
    )

    latest_val = test_cutoffs[0] - embargo_delta
    val_cutoffs = tuple(
        sorted(latest_val - i * step_delta for i in range(n_val_cutoffs))
    )

    earliest_allowed = min_ts + timedelta(days=min_history_days)
    latest_train = val_cutoffs[0] - embargo_delta

    train_list: list[pd.Timestamp] = []
    cursor = latest_train
    while cursor >= earliest_allowed:
        train_list.append(cursor)
        cursor = cursor - step_delta
    train_cutoffs = tuple(sorted(train_list))

    if not train_cutoffs:
        raise ValueError(
            "Insufficient date span to construct chronological train/val/test cutoffs with "
            f"horizon_days={horizon_days}, step_days={step}, min_history_days={min_history_days}, "
            f"n_val_cutoffs={n_val_cutoffs}, n_test_cutoffs={n_test_cutoffs}"
        )

    cutoffs = SplitCutoffs(
        train=train_cutoffs,
        val=val_cutoffs,
        test=test_cutoffs,
        horizon_days=horizon_days,
    )
    validate_split_cutoffs(cutoffs, max_order_ts=max_ts)
    return cutoffs


def make_chronological_splits(
    transactions: pd.DataFrame,
    *,
    horizon_days: int = 30,
    step_days: int | None = None,
    min_history_days: int = 90,
    n_val_cutoffs: int = 2,
    n_test_cutoffs: int = 2,
    cutoffs: SplitCutoffs | None = None,
) -> ChronologicalSplits:
    """Create leakage-safe chronological train/val/test feature and target DataFrames."""
    tx = validate_transactions(transactions)

    if cutoffs is None:
        resolved_cutoffs = generate_rolling_cutoffs(
            tx,
            horizon_days=horizon_days,
            step_days=step_days,
            min_history_days=min_history_days,
            n_val_cutoffs=n_val_cutoffs,
            n_test_cutoffs=n_test_cutoffs,
        )
    else:
        resolved_cutoffs = SplitCutoffs(
            train=tuple(to_utc_timestamp(d) for d in cutoffs.train),
            val=tuple(to_utc_timestamp(d) for d in cutoffs.val),
            test=tuple(to_utc_timestamp(d) for d in cutoffs.test),
            horizon_days=cutoffs.horizon_days,
        )
        validate_split_cutoffs(resolved_cutoffs, max_order_ts=tx["order_ts"].max())

    train_df = build_multi_cutoff_dataset(
        tx,
        resolved_cutoffs.train,
        horizon_days=resolved_cutoffs.horizon_days,
        include_target=True,
    )
    val_df = build_multi_cutoff_dataset(
        tx,
        resolved_cutoffs.val,
        horizon_days=resolved_cutoffs.horizon_days,
        include_target=True,
    )
    test_df = build_multi_cutoff_dataset(
        tx,
        resolved_cutoffs.test,
        horizon_days=resolved_cutoffs.horizon_days,
        include_target=True,
    )

    return ChronologicalSplits(
        train=train_df,
        val=val_df,
        test=test_df,
        cutoffs=resolved_cutoffs,
    )
