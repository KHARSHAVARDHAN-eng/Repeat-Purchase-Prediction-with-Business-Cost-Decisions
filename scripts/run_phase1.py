"""Run Phase 1 end-to-end: ingest transactions, build leakage-safe splits, and evaluate baselines."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_settings
from src.data.features import TARGET_COLUMN
from src.data.ingest import generate_synthetic_transactions, load_transactions
from src.data.splits import ChronologicalSplits, make_chronological_splits
from src.models.baseline import BaselineEvaluation, fit_and_evaluate_baselines


def _build_parser() -> argparse.ArgumentParser:
    settings = load_settings()
    parser = argparse.ArgumentParser(
        description="Run Phase 1 data pipeline and baseline evaluation."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional CSV/Parquet transaction export path. Uses deterministic synthetic data if omitted.",
    )
    parser.add_argument(
        "--n-customers",
        type=int,
        default=1500,
        help="Number of synthetic customers when --input is omitted (default: 1500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for synthetic generation and baselines (default: 42).",
    )
    parser.add_argument(
        "--horizon-days",
        type=int,
        default=settings.horizon_days,
        help=f"Repeat-purchase prediction horizon in days (default: {settings.horizon_days}).",
    )
    parser.add_argument(
        "--min-history-days",
        type=int,
        default=90,
        help="Minimum warm-up history days before the first training cutoff (default: 90).",
    )
    parser.add_argument(
        "--n-val-cutoffs",
        type=int,
        default=2,
        help="Number of rolling validation cutoffs (default: 2).",
    )
    parser.add_argument(
        "--n-test-cutoffs",
        type=int,
        default=2,
        help="Number of rolling test cutoffs (default: 2).",
    )
    return parser


def _print_split_summary(splits: ChronologicalSplits) -> None:
    print("\n=== Chronological Split Summary ===")
    print(f"Horizon: {splits.cutoffs.horizon_days} days")
    header = f"{'Split':<8} {'Cutoffs':>8} {'Date Range':<27} {'Rows':>8} {'Customers':>10} {'Pos Rate':>10}"
    print(header)
    print("-" * len(header))

    for name, df, cutoffs in (
        ("train", splits.train, splits.cutoffs.train),
        ("val", splits.val, splits.cutoffs.val),
        ("test", splits.test, splits.cutoffs.test),
    ):
        date_range = f"{cutoffs[0].date()} .. {cutoffs[-1].date()}"
        pos_rate = float(df[TARGET_COLUMN].mean()) if len(df) else 0.0
        n_cust = int(df["customer_id"].nunique()) if len(df) else 0
        print(
            f"{name:<8} {len(cutoffs):>8} {date_range:<27} {len(df):>8,} {n_cust:>10,} {pos_rate:>9.2%}"
        )


def _print_baseline_metrics(results: dict[str, BaselineEvaluation]) -> None:
    print("\n=== Baseline Evaluation Metrics ===")
    header = (
        f"{'Model':<22} {'Split':<6} {'BaseRate':>9} {'PR-AUC':>8} "
        f"{'ROC-AUC':>8} {'Lift@10%':>9} {'Lift@20%':>9} {'Brier':>8}"
    )
    print(header)
    print("-" * len(header))

    for model_name, evaluation in results.items():
        for split_name, metrics in (
            ("train", evaluation.train_metrics),
            ("val", evaluation.val_metrics),
            ("test", evaluation.test_metrics),
        ):
            print(
                f"{model_name:<22} {split_name:<6} "
                f"{metrics['base_rate']:>8.2%} "
                f"{metrics['pr_auc']:>8.4f} "
                f"{metrics['roc_auc']:>8.4f} "
                f"{metrics['lift_at_10pct']:>8.2f}x "
                f"{metrics['lift_at_20pct']:>8.2f}x "
                f"{metrics['brier_score']:>8.4f}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.input is not None:
        transactions = load_transactions(args.input)
        source_desc = str(args.input)
    else:
        transactions = generate_synthetic_transactions(
            n_customers=args.n_customers,
            seed=args.seed,
        )
        source_desc = f"synthetic (n_customers={args.n_customers}, seed={args.seed})"

    print("=== Phase 1: Repeat-Purchase Data & Baseline Pipeline ===")
    print(f"Source:       {source_desc}")
    print(f"Transactions: {len(transactions):,} orders across {transactions['customer_id'].nunique():,} customers")
    print(
        f"Date Span:    {transactions['order_ts'].min().date()} .. {transactions['order_ts'].max().date()}"
    )

    splits = make_chronological_splits(
        transactions,
        horizon_days=args.horizon_days,
        min_history_days=args.min_history_days,
        n_val_cutoffs=args.n_val_cutoffs,
        n_test_cutoffs=args.n_test_cutoffs,
    )
    _print_split_summary(splits)

    results = fit_and_evaluate_baselines(splits, random_state=args.seed)
    _print_baseline_metrics(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
