"""Run Phase 3 end-to-end: business-cost optimization, SHAP explanations, drift/PSI, and slicing."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.ingest import generate_synthetic_transactions, load_transactions
from src.data.splits import make_chronological_splits
from src.decision.cost_engine import (
    CostMatrix,
    compare_profit_policies,
    run_cost_sensitivity_analysis,
)
from src.decision.explain import (
    compute_shap_explanations,
    get_customer_reason_codes,
    get_global_feature_importance,
)
from src.models.baseline import fit_and_evaluate_baselines
from src.monitoring.drift import (
    compute_feature_drift,
    compute_score_drift,
    compute_segment_slices,
)

DEFAULT_REAL_DATA_PATH: Path = _PROJECT_ROOT / "data" / "processed" / "online_retail_ii.parquet"
DEFAULT_PHASE2_DIR: Path = _PROJECT_ROOT / "artifacts" / "phase2"
DEFAULT_PHASE3_DIR: Path = _PROJECT_ROOT / "artifacts" / "phase3"


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy scalars so JSON output is strictly RFC-8259 compliant."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 business-cost decisions, SHAP explainability, and drift monitoring."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Optional CSV/Parquet transactions path. Defaults to "
            "data/processed/online_retail_ii.parquet if present, else synthetic data."
        ),
    )
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=DEFAULT_PHASE2_DIR,
        help=f"Directory containing Phase 2 manifest and joblib models (default: {DEFAULT_PHASE2_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PHASE3_DIR,
        help=f"Directory to save Phase 3 summary JSON (default: {DEFAULT_PHASE3_DIR}).",
    )
    parser.add_argument(
        "--n-customers",
        type=int,
        default=1500,
        help="Synthetic customer count when falling back to synthetic data (default: 1500).",
    )
    parser.add_argument(
        "--contact-cost",
        type=float,
        default=5.0,
        help="Base scenario fixed outreach cost per targeted customer (default: 5.0).",
    )
    parser.add_argument(
        "--discount-cost",
        type=float,
        default=15.0,
        help="Base scenario discount cost redeemed by targeted buyers (default: 15.0).",
    )
    parser.add_argument(
        "--lift-multiplier",
        type=float,
        default=0.25,
        help="Base scenario incremental conversion margin attribution factor (default: 0.25).",
    )
    parser.add_argument(
        "--shap-max-samples",
        type=int,
        default=1000,
        help="Max test rows sampled for SHAP global & local explanations (default: 1000).",
    )
    parser.add_argument(
        "--top-k-reasons",
        type=int,
        default=5,
        help="Number of SHAP reason codes per sample customer (default: 5).",
    )
    return parser


def _resolve_input_transactions(
    input_path: Path | None,
    *,
    n_customers: int,
    seed: int,
) -> tuple[pd.DataFrame, str]:
    if input_path is not None:
        return load_transactions(input_path), str(input_path)
    if DEFAULT_REAL_DATA_PATH.is_file():
        return load_transactions(DEFAULT_REAL_DATA_PATH), str(DEFAULT_REAL_DATA_PATH)
    return (
        generate_synthetic_transactions(n_customers=n_customers, seed=seed),
        f"synthetic (n_customers={n_customers}, seed={seed})",
    )


def _select_sample_customer_positions(
    probs: np.ndarray,
    threshold: float,
) -> list[tuple[str, int]]:
    """Pick 3 illustrative customers: high-propensity, borderline near threshold, and low-propensity."""
    n = len(probs)
    if n == 0:
        return []
    high_idx = int(np.argmax(probs))
    border_idx = int(np.argmin(np.abs(probs - threshold)))
    low_idx = int(np.argmin(probs))

    chosen: list[tuple[str, int]] = []
    seen: set[int] = set()
    for tag, idx in (
        ("High-Propensity Targeted", high_idx),
        ("Borderline Near Threshold", border_idx),
        ("Low-Propensity Untargeted", low_idx),
    ):
        if idx not in seen:
            chosen.append((tag, idx))
            seen.add(idx)
    return chosen


def _print_profit_table(comp_df: pd.DataFrame, cost_matrix: CostMatrix) -> None:
    print(
        f"\n=== Test Profit Comparison (Val-Selected Thresholds | "
        f"contact=${cost_matrix.contact_cost:.2f}, discount=${cost_matrix.discount_cost:.2f}, "
        f"lift={cost_matrix.lift_multiplier:.2f}) ==="
    )
    header = (
        f"{'Policy':<32} {'Val Thr':>8} {'Test Tgt%':>10} {'Prec':>7} {'Rec':>7} "
        f"{'Test Spend':>12} {'Test Profit':>13} {'ROI':>8} {'vs All':>12}"
    )
    print(header)
    print("-" * len(header))
    for _, row in comp_df.iterrows():
        thr_str = "none" if row["val_threshold"] > 1.0 else f"{row['val_threshold']:.2f}"
        print(
            f"{row['policy']:<32} {thr_str:>8} "
            f"{row['test_targeted_rate']:>9.1%} "
            f"{row['test_precision']:>6.1%} "
            f"{row['test_recall']:>6.1%} "
            f"${row['test_total_spend']:>11,.2f} "
            f"${row['test_net_profit']:>12,.2f} "
            f"{row['test_roi']:>7.1%} "
            f"${row['test_profit_lift_vs_target_all']:>11,.2f}"
        )


def _print_sensitivity_table(sens_df: pd.DataFrame) -> None:
    print("\n=== Cost & Discount Sensitivity Analysis (Champion on Test) ===")
    header = (
        f"{'Scenario':<22} {'Cntct':>6} {'Disc':>6} {'Lift':>5} {'Thr':>6} "
        f"{'Tgt%':>7} {'Champ Profit':>14} {'All Profit':>13} {'vs All':>13} {'ROI':>8}"
    )
    print(header)
    print("-" * len(header))
    for _, row in sens_df.iterrows():
        thr_str = "none" if row["val_threshold"] > 1.0 else f"{row['val_threshold']:.2f}"
        print(
            f"{row['scenario']:<22} "
            f"${row['contact_cost']:>5.2f} "
            f"${row['discount_cost']:>5.2f} "
            f"{row['lift_multiplier']:>5.2f} "
            f"{thr_str:>6} "
            f"{row['test_targeted_rate']:>6.1%} "
            f"${row['champion_test_profit']:>13,.2f} "
            f"${row['target_all_test_profit']:>12,.2f} "
            f"${row['lift_vs_target_all']:>12,.2f} "
            f"{row['champion_test_roi']:>7.1%}"
        )


def _print_shap_summary(
    global_df: pd.DataFrame,
    sample_reasons: list[dict[str, Any]],
    sample_tags: list[str],
    threshold: float,
) -> None:
    print("\n=== Top 10 Global SHAP Feature Drivers (Champion Base Model) ===")
    header = f"{'Rank':>4} {'Feature':<34} {'Mean |SHAP|':>12} {'Mean SHAP':>11} {'Share':>8}"
    print(header)
    print("-" * len(header))
    for _, row in global_df.head(10).iterrows():
        print(
            f"{int(row['rank']):>4} {row['feature']:<34} "
            f"{row['mean_abs_shap']:>12.4f} {row['mean_shap']:>+11.4f} {row['importance_share']:>7.1%}"
        )

    print("\n=== Sample Per-Customer SHAP Reason Codes ===")
    for tag, cust in zip(sample_tags, sample_reasons, strict=True):
        prob = cust["predicted_prob"]
        action = "TARGET" if (prob is not None and prob >= threshold) else "HOLD"
        print(f"- [{tag}] customer_id={cust['customer_id']} | p={prob:.4f} | action={action}")
        for r in cust["reasons"]:
            val_str = "missing" if r["value"] is None else f"{r['value']:.2f}"
            print(
                f"    {r['feature']:<32} value={val_str:<10} "
                f"shap={r['shap_impact']:+.4f} ({r['direction']})"
            )


def _print_drift_and_segments(
    feature_drift_df: pd.DataFrame,
    score_drift: dict[str, Any],
    segment_df: pd.DataFrame,
) -> None:
    print("\n=== Prediction-Score & Target Base-Rate Drift (Val -> Test) ===")
    print(
        f"Score PSI:        {score_drift['psi']:.4f} ({score_drift['psi_status']}) | "
        f"KS={score_drift['ks_stat']:.4f} (p={score_drift['ks_pvalue']:.2e})"
    )
    print(
        f"Mean Score Shift: {score_drift['ref_mean_score']:.4f} -> {score_drift['cur_mean_score']:.4f} "
        f"({score_drift['mean_score_shift']:+.4f})"
    )
    if "ref_positive_rate" in score_drift:
        print(
            f"Actual Pos Rate:  {score_drift['ref_positive_rate']:.2%} -> "
            f"{score_drift['cur_positive_rate']:.2%} "
            f"(shift={score_drift['positive_rate_shift']:+.2%}, "
            f"test calibration gap={score_drift['cur_calibration_gap']:+.2%})"
        )

    print("\n=== Top Feature Drift Checks (Train+Val Reference -> Test) ===")
    f_header = (
        f"{'Feature':<34} {'PSI':>8} {'Status':<18} {'KS':>7} {'KS p-val':>10} {'Std Shift':>10}"
    )
    print(f_header)
    print("-" * len(f_header))
    for _, row in feature_drift_df.head(8).iterrows():
        print(
            f"{row['feature']:<34} {row['psi']:>8.4f} {row['psi_status']:<18} "
            f"{row['ks_stat']:>7.4f} {row['ks_pvalue']:>10.2e} "
            f"{row['standardized_mean_shift']:>+10.3f}"
        )

    print("\n=== Segment-Level Test Profit & Performance Slices ===")
    s_header = (
        f"{'Dimension':<14} {'Segment':<18} {'Count':>7} {'Act%':>7} {'Pred%':>7} "
        f"{'Gap':>7} {'Tgt%':>7} {'Net Profit':>12} {'PR-AUC':>8}"
    )
    print(s_header)
    print("-" * len(s_header))
    for _, row in segment_df.iterrows():
        pr_str = "n/a" if pd.isna(row["pr_auc"]) else f"{row['pr_auc']:.4f}"
        print(
            f"{row['slice_dimension']:<14} {row['segment']:<18} "
            f"{int(row['n_customers']):>7,} "
            f"{row['actual_repeat_rate']:>6.1%} "
            f"{row['mean_pred_prob']:>6.1%} "
            f"{row['calibration_gap']:>+6.1%} "
            f"{row['targeted_rate']:>6.1%} "
            f"${row['net_profit']:>11,.2f} "
            f"{pr_str:>8}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    phase2_dir = Path(args.phase2_dir).resolve()
    manifest_path = phase2_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Phase 2 manifest not found at {manifest_path}; run scripts/run_phase2.py first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seed = int(manifest["config"]["seed"])
    horizon_days = int(manifest["config"]["horizon_days"])
    feature_columns = list(manifest.get("feature_columns", FEATURE_COLUMNS))
    best_family = str(manifest["best_model"]["model_family"])
    best_cal = str(manifest["best_model"]["calibration_method"])
    champion_label = f"champion:{best_family} ({best_cal})"

    best_model = joblib.load(phase2_dir / "best_model.joblib")
    best_base_model = joblib.load(phase2_dir / "best_base_model.joblib")

    transactions, source_desc = _resolve_input_transactions(
        args.input,
        n_customers=args.n_customers,
        seed=seed,
    )

    print("=== Phase 3: Business-Cost Decisions, SHAP Explainability & Drift Monitoring ===")
    print(f"Source:        {source_desc}")
    print(f"Phase 2 Model: {champion_label} (loaded from {phase2_dir})")

    splits = make_chronological_splits(
        transactions,
        horizon_days=horizon_days,
        min_history_days=90,
        n_val_cutoffs=2,
        n_test_cutoffs=2,
    )

    X_val = splits.val.loc[:, feature_columns]
    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=int)
    X_test = splits.test.loc[:, feature_columns]
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)

    # Fit Phase 1 baselines strictly on train for apples-to-apples profit comparison on test
    baselines = fit_and_evaluate_baselines(splits, feature_columns=feature_columns, random_state=seed)
    champ_val_probs = best_model.predict_proba(X_val)[:, 1]
    champ_test_probs = best_model.predict_proba(X_test)[:, 1]

    model_predictions = {
        "rfm_rule": (baselines["rfm_rule"].val_probabilities, baselines["rfm_rule"].test_probabilities),
        "logistic_regression": (
            baselines["logistic_regression"].val_probabilities,
            baselines["logistic_regression"].test_probabilities,
        ),
        champion_label: (champ_val_probs, champ_test_probs),
    }

    # 1. Base-case business-cost policy comparison
    base_cost = CostMatrix(
        contact_cost=args.contact_cost,
        discount_cost=args.discount_cost,
        lift_multiplier=args.lift_multiplier,
        name="base_campaign",
    )
    comparison = compare_profit_policies(
        splits.val,
        splits.test,
        y_val,
        y_test,
        model_predictions,
        base_cost,
    )
    champion_threshold = comparison.val_thresholds[champion_label]
    _print_profit_table(comparison.comparison_table, base_cost)

    # 2. Cost/discount sensitivity check across 3 business scenarios
    sensitivity_scenarios = [
        CostMatrix(
            contact_cost=1.5,
            discount_cost=8.0,
            lift_multiplier=0.25,
            name="low_cost_digital",
        ),
        base_cost,
        CostMatrix(
            contact_cost=8.0,
            discount_cost=25.0,
            lift_multiplier=0.20,
            name="high_discount_tight",
        ),
    ]
    sensitivity_df = run_cost_sensitivity_analysis(
        splits.val,
        splits.test,
        y_val,
        y_test,
        model_predictions,
        sensitivity_scenarios,
        champion_policy_name=champion_label,
    )
    _print_sensitivity_table(sensitivity_df)

    # 3. SHAP TreeExplainer global importance + sample customer reason codes
    shap_result = compute_shap_explanations(
        best_base_model,
        X_test,
        feature_columns=feature_columns,
        max_samples=args.shap_max_samples,
        seed=seed,
    )
    global_shap_df = get_global_feature_importance(shap_result)
    sampled_customer_ids = splits.test["customer_id"].iloc[shap_result.row_indices].tolist()
    sampled_probs = champ_test_probs[shap_result.row_indices]

    sample_picks = _select_sample_customer_positions(sampled_probs, threshold=champion_threshold)
    sample_tags = [tag for tag, _ in sample_picks]
    sample_positions = [pos for _, pos in sample_picks]
    sample_reasons = get_customer_reason_codes(
        shap_result,
        customer_ids=sampled_customer_ids,
        predicted_probs=sampled_probs,
        row_positions=sample_positions,
        top_k=args.top_k_reasons,
    )
    _print_shap_summary(global_shap_df, sample_reasons, sample_tags, threshold=champion_threshold)

    # 4. Feature drift (train+val -> test), score & base-rate drift (val -> test), and segment slices
    reference_df = pd.concat([splits.train, splits.val], ignore_index=True)
    feature_drift_df = compute_feature_drift(
        reference_df,
        splits.test,
        feature_columns=feature_columns,
    )
    score_drift = compute_score_drift(
        champ_val_probs,
        champ_test_probs,
        reference_labels=y_val,
        current_labels=y_test,
    )
    segment_df = compute_segment_slices(
        splits.test,
        y_test,
        champ_test_probs,
        base_cost,
        threshold=champion_threshold,
        reference_df=reference_df,
    )
    _print_drift_and_segments(feature_drift_df, score_drift, segment_df)

    # 5. Persist Phase 3 summary JSON under artifacts/phase3/
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    summary_payload = _sanitize_json(
        {
            "phase": 3,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": source_desc,
            "champion": {
                "label": champion_label,
                "model_family": best_family,
                "calibration_method": best_cal,
                "val_optimal_threshold": champion_threshold,
            },
            "base_cost_matrix": base_cost.to_dict(),
            "profit_comparison": comparison.comparison_table.to_dict(orient="records"),
            "cost_sensitivity": sensitivity_df.to_dict(orient="records"),
            "global_shap_importance": global_shap_df.to_dict(orient="records"),
            "sample_customer_explanations": [
                {"profile": tag, **cust}
                for tag, cust in zip(sample_tags, sample_reasons, strict=True)
            ],
            "score_and_target_drift_val_to_test": score_drift,
            "feature_drift_trainval_to_test": feature_drift_df.to_dict(orient="records"),
            "segment_slices_test": segment_df.to_dict(orient="records"),
        }
    )
    summary_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved Phase 3 summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
