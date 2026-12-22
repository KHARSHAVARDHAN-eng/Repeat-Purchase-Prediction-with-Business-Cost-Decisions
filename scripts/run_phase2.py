"""Run Phase 2 end-to-end: GBDT Optuna tuning, calibration comparison, MLflow logging, and manifest."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_settings
from src.data.features import TARGET_COLUMN
from src.data.ingest import generate_synthetic_transactions, load_transactions
from src.data.splits import ChronologicalSplits, make_chronological_splits
from src.models.train_gbdt import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_EXPERIMENT_NAME,
    SUPPORTED_CALIBRATION_METHODS,
    SUPPORTED_GBDT_MODELS,
    SUPPORTED_TUNE_METRICS,
    Phase2Results,
    run_phase2_training,
)


def _build_parser() -> argparse.ArgumentParser:
    settings = load_settings()
    parser = argparse.ArgumentParser(
        description="Run Phase 2 GBDT tuning, probability calibration, and MLflow logging."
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
        help="Deterministic RNG seed (default: 42).",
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
    parser.add_argument(
        "--n-trials",
        type=int,
        default=12,
        help="Number of Optuna tuning trials per GBDT family (default: 12).",
    )
    parser.add_argument(
        "--tune-metric",
        type=str,
        choices=list(SUPPORTED_TUNE_METRICS),
        default="pr_auc",
        help="Validation metric optimized by Optuna (default: pr_auc).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(SUPPORTED_GBDT_MODELS),
        default=list(SUPPORTED_GBDT_MODELS),
        help="GBDT model families to train and tune (default: lightgbm xgboost).",
    )
    parser.add_argument(
        "--calibration-methods",
        nargs="+",
        choices=list(SUPPORTED_CALIBRATION_METHODS),
        default=list(SUPPORTED_CALIBRATION_METHODS),
        help="Probability calibration methods to compare (default: sigmoid isotonic).",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=3,
        help="Number of out-of-fold train splits for probability calibration (default: 3).",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help=f"Directory to save local model artifacts and manifest (default: {DEFAULT_ARTIFACT_DIR}).",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        type=str,
        default=None,
        help="Optional MLflow tracking URI override (defaults to MLFLOW_TRACKING_URI setting).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=DEFAULT_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_EXPERIMENT_NAME}).",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow logging while still saving local artifacts/manifest.",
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


def _format_metric_row(label: str, split_name: str, metrics: dict[str, float]) -> str:
    return (
        f"{label:<32} {split_name:<5} "
        f"{metrics['pr_auc']:>8.4f} "
        f"{metrics['roc_auc']:>8.4f} "
        f"{metrics['lift_at_10pct']:>8.2f}x "
        f"{metrics['lift_at_20pct']:>8.2f}x "
        f"{metrics['brier_score']:>8.4f} "
        f"{metrics['log_loss']:>8.4f} "
        f"{metrics['ece']:>8.4f}"
    )


def _print_calibration_comparison(results: Phase2Results) -> None:
    print("\n=== Uncalibrated vs. Calibrated GBDT Comparison ===")
    header = (
        f"{'Model / Calibration':<32} {'Split':<5} {'PR-AUC':>8} {'ROC-AUC':>8} "
        f"{'Lift@10%':>9} {'Lift@20%':>9} {'Brier':>8} {'LogLoss':>8} {'ECE':>8}"
    )
    print(header)
    print("-" * len(header))

    for family, family_res in results.models.items():
        for variant_name, variant in family_res.variants.items():
            marker = " *" if variant_name == family_res.best_calibration_method else ""
            label = f"{family} ({variant_name}){marker}"
            print(_format_metric_row(label, "val", variant.val_metrics))
            print(_format_metric_row(label, "test", variant.test_metrics))


def _print_overall_comparison(results: Phase2Results) -> None:
    print("\n=== Phase 2 GBDTs vs. Phase 1 Baselines ===")
    header = (
        f"{'Model':<32} {'Split':<5} {'PR-AUC':>8} {'ROC-AUC':>8} "
        f"{'Lift@10%':>9} {'Lift@20%':>9} {'Brier':>8} {'LogLoss':>8} {'ECE':>8}"
    )
    print(header)
    print("-" * len(header))

    for base_name, split_metrics in results.baselines.items():
        label = f"baseline:{base_name}"
        print(_format_metric_row(label, "val", split_metrics["val"]))
        print(_format_metric_row(label, "test", split_metrics["test"]))

    for family, family_res in results.models.items():
        is_champ = family == results.best_model_family
        champ_tag = " [BEST]" if is_champ else ""
        label = f"gbdt:{family} ({family_res.best_calibration_method}){champ_tag}"
        print(_format_metric_row(label, "val", family_res.selected_variant.val_metrics))
        print(_format_metric_row(label, "test", family_res.selected_variant.test_metrics))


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

    print("=== Phase 2: GBDT Tuning, Calibration & MLflow Tracking ===")
    print(f"Source:       {source_desc}")
    print(
        f"Transactions: {len(transactions):,} orders across "
        f"{transactions['customer_id'].nunique():,} customers"
    )
    print(
        f"Tuning:       models={args.models}, n_trials={args.n_trials}, "
        f"metric={args.tune_metric}, seed={args.seed}"
    )

    splits = make_chronological_splits(
        transactions,
        horizon_days=args.horizon_days,
        min_history_days=args.min_history_days,
        n_val_cutoffs=args.n_val_cutoffs,
        n_test_cutoffs=args.n_test_cutoffs,
    )
    _print_split_summary(splits)

    results = run_phase2_training(
        splits,
        model_families=args.models,
        n_trials=args.n_trials,
        tune_metric=args.tune_metric,
        calibration_methods=args.calibration_methods,
        cv_splits=args.cv_splits,
        seed=args.seed,
        artifact_dir=args.artifact_dir,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        experiment_name=args.experiment_name,
        enable_mlflow=not args.no_mlflow,
    )

    _print_calibration_comparison(results)
    _print_overall_comparison(results)

    print("\n=== Artifacts & MLflow Summary ===")
    print(
        f"Selected Champion: {results.best_model_family} "
        f"(calibration={results.best_calibration_method})"
    )
    print(f"Local Manifest:    {results.manifest_path}")
    print(f"MLflow Tracking:   {results.mlflow_tracking_uri}")
    if results.mlflow_parent_run_id:
        print(f"MLflow Parent Run: {results.mlflow_parent_run_id}")
        for family, run_id in results.mlflow_child_run_ids.items():
            print(f"MLflow Child Run ({family}): {run_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
