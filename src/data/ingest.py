"""Transaction ingestion: deterministic synthetic generator and CSV/Parquet loader."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "customer_id",
    "order_id",
    "order_ts",
    "revenue",
    "margin_rate",
)


def to_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """Convert a date/timestamp-like value into a timezone-aware UTC Timestamp."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp value: {value!r}")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def validate_transactions(
    df: pd.DataFrame,
    *,
    drop_non_positive_revenue: bool = False,
) -> pd.DataFrame:
    """Validate, coerce, and canonically sort a transactions DataFrame."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Transactions DataFrame missing required columns: {missing}")

    out = df.loc[:, list(REQUIRED_COLUMNS)].copy()

    if out["customer_id"].isna().any() or out["order_id"].isna().any():
        raise ValueError("customer_id and order_id must not contain nulls")

    out["customer_id"] = out["customer_id"].astype(str).str.strip()
    out["order_id"] = out["order_id"].astype(str).str.strip()
    if (out["customer_id"] == "").any() or (out["order_id"] == "").any():
        raise ValueError("customer_id and order_id must be non-empty strings")

    if pd.api.types.is_datetime64_any_dtype(out["order_ts"]):
        out["order_ts"] = pd.to_datetime(out["order_ts"], utc=True, errors="raise")
    else:
        out["order_ts"] = pd.to_datetime(
            out["order_ts"], utc=True, format="mixed", errors="raise"
        )
    if out["order_ts"].isna().any():
        raise ValueError("order_ts must not contain NaT values")

    out["revenue"] = pd.to_numeric(out["revenue"], errors="raise").astype(float)
    out["margin_rate"] = pd.to_numeric(out["margin_rate"], errors="raise").astype(float)

    if not np.isfinite(out["revenue"]).all():
        raise ValueError("revenue must contain only finite numeric values")
    if not np.isfinite(out["margin_rate"]).all():
        raise ValueError("margin_rate must contain only finite numeric values")

    if drop_non_positive_revenue:
        out = out.loc[out["revenue"] > 0.0].copy()
    elif (out["revenue"] <= 0.0).any():
        raise ValueError(
            "revenue must be strictly positive (pass drop_non_positive_revenue=True to filter returns)"
        )

    if ((out["margin_rate"] < 0.0) | (out["margin_rate"] > 1.0)).any():
        raise ValueError("margin_rate must lie within [0.0, 1.0]")

    if out["order_id"].duplicated().any():
        raise ValueError("order_id values must be unique")

    out = out.sort_values(
        by=["order_ts", "customer_id", "order_id"],
        ascending=True,
        kind="mergesort",
    ).reset_index(drop=True)
    return out


def generate_synthetic_transactions(
    *,
    n_customers: int = 1200,
    start_date: str | pd.Timestamp = "2024-01-01",
    end_date: str | pd.Timestamp = "2025-06-30",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic e-commerce transactions with latent customer repeat behavior.

    Customers belong to heterogeneous behavioral archetypes (loyal, regular, occasional,
    and one-time/churn-prone) with customer-specific inter-purchase cadence, survival/churn
    probabilities, order sizes, and margin rates so repeat-purchase models have realistic signal.
    """
    if n_customers <= 0:
        raise ValueError("n_customers must be positive")

    start_ts = to_utc_timestamp(start_date)
    end_ts = to_utc_timestamp(end_date)
    total_days = (end_ts - start_ts).total_seconds() / 86400.0
    if total_days < 60:
        raise ValueError("Date span between start_date and end_date must be at least 60 days")

    rng = np.random.default_rng(seed)

    # Archetypes: 0=loyal, 1=regular, 2=occasional, 3=churn-prone
    archetype_probs = np.array([0.18, 0.30, 0.30, 0.22])
    mean_gap_by_type = np.array([16.0, 32.0, 68.0, 110.0])
    churn_prob_by_type = np.array([0.04, 0.12, 0.28, 0.62])
    rev_mu_by_type = np.array([4.35, 4.05, 3.85, 3.65])
    margin_mean_by_type = np.array([0.42, 0.36, 0.32, 0.28])

    archetypes = rng.choice(len(archetype_probs), size=n_customers, p=archetype_probs)
    # Acquire customers across the first 75% of the date span so cohorts mature before test cutoffs
    acq_span_days = max(1.0, total_days * 0.75)
    # Bias earlier acquisitions slightly so early rolling cutoffs have healthy customer volume
    acq_offsets = rng.beta(a=0.8, b=1.6, size=n_customers) * acq_span_days

    records: list[tuple[str, pd.Timestamp, float, float]] = []

    for idx in range(n_customers):
        cust_id = f"CUST_{idx + 1:05d}"
        arch = int(archetypes[idx])

        # Customer-specific latent parameters
        cust_mean_gap = mean_gap_by_type[arch] * float(rng.lognormal(mean=0.0, sigma=0.25))
        cust_churn_prob = float(np.clip(churn_prob_by_type[arch] * rng.uniform(0.7, 1.3), 0.01, 0.92))
        cust_rev_mu = rev_mu_by_type[arch] + float(rng.normal(0.0, 0.28))
        cust_margin_base = float(np.clip(margin_mean_by_type[arch] + rng.normal(0.0, 0.05), 0.12, 0.72))

        current_day = float(acq_offsets[idx])
        order_count = 0

        while current_day <= total_days and order_count < 60:
            order_ts = start_ts + pd.to_timedelta(current_day, unit="D")
            if order_ts > end_ts:
                break

            revenue = float(np.round(max(5.0, rng.lognormal(mean=cust_rev_mu, sigma=0.35)), 2))
            margin_rate = float(np.round(np.clip(cust_margin_base + rng.normal(0.0, 0.04), 0.08, 0.80), 4))
            records.append((cust_id, order_ts, revenue, margin_rate))
            order_count += 1

            # Stochastic churn after each order (slightly decreasing churn for established repeat buyers)
            effective_churn = cust_churn_prob * (0.92 ** min(order_count - 1, 6))
            if rng.random() < effective_churn:
                break

            # Gamma inter-purchase interval gives realistic cadence clustering around cust_mean_gap
            gap_days = float(rng.gamma(shape=2.2, scale=cust_mean_gap / 2.2))
            gap_days = max(0.5, gap_days)
            current_day += gap_days

    df = pd.DataFrame(records, columns=["customer_id", "order_ts", "revenue", "margin_rate"])
    df = df.sort_values(by=["order_ts", "customer_id"], ascending=True, kind="mergesort").reset_index(
        drop=True
    )
    df.insert(1, "order_id", [f"ORD_{i + 1:07d}" for i in range(len(df))])
    return validate_transactions(df)


def load_transactions(
    path: str | Path,
    *,
    column_mapping: Mapping[str, str] | None = None,
    default_margin_rate: float | None = None,
    drop_non_positive_revenue: bool = False,
) -> pd.DataFrame:
    """Load real or synthetic transaction exports from CSV or Parquet into canonical schema."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Transaction file not found: {file_path}")

    suffixes = [s.lower() for s in file_path.suffixes]
    if ".parquet" in suffixes or ".pq" in suffixes:
        raw_df = pd.read_parquet(file_path)
    elif ".csv" in suffixes:
        raw_df = pd.read_csv(file_path)
    else:
        raise ValueError(
            f"Unsupported transaction file format for {file_path.name!r}; expected CSV or Parquet"
        )

    if column_mapping:
        raw_df = raw_df.rename(columns=dict(column_mapping))

    if "margin_rate" not in raw_df.columns and default_margin_rate is not None:
        raw_df["margin_rate"] = float(default_margin_rate)

    return validate_transactions(
        raw_df,
        drop_non_positive_revenue=drop_non_positive_revenue,
    )


def save_transactions(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist validated transactions to CSV or Parquet."""
    validated = validate_transactions(df)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    suffixes = [s.lower() for s in file_path.suffixes]
    if ".parquet" in suffixes or ".pq" in suffixes:
        validated.to_parquet(file_path, index=False)
    elif ".csv" in suffixes:
        validated.to_csv(file_path, index=False)
    else:
        raise ValueError(f"Unsupported output format for {file_path.name!r}; expected CSV or Parquet")
    return file_path
