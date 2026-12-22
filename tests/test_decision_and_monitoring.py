"""Phase 3 unit tests: business-cost math, threshold optimality, SHAP reason codes, PSI drift, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from scripts.run_phase3 import main as run_phase3_main
from src.data.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.ingest import generate_synthetic_transactions, save_transactions
from src.data.splits import make_chronological_splits
from src.decision.cost_engine import (
    CostMatrix,
    compare_profit_policies,
    evaluate_policy_at_threshold,
    run_cost_sensitivity_analysis,
    sweep_profit_thresholds,
)
from src.decision.explain import (
    compute_shap_explanations,
    get_customer_reason_codes,
    get_global_feature_importance,
)
from src.models.train_gbdt import run_phase2_training
from src.monitoring.drift import (
    compute_feature_drift,
    compute_psi,
    compute_score_drift,
    compute_segment_slices,
)


def test_cost_matrix_profit_math_and_expected_margin_options() -> None:
    cm = CostMatrix(contact_cost=5.0, discount_cost=15.0, lift_multiplier=0.25)

    # 4 customers:
    # 0: targeted=1, y=1, margin=120 -> 0.25*120 - 5 - 15 = +10.0
    # 1: targeted=1, y=0, margin=120 -> -5.0
    # 2: targeted=0, y=1, margin=200 -> 0.0 (not targeted)
    # 3: targeted=0, y=0, margin=80  -> 0.0 (not targeted)
    y_true = np.array([1, 0, 1, 0])
    targeted = np.array([True, True, False, False])
    margin = np.array([120.0, 120.0, 200.0, 80.0])

    realized = cm.realized_profit_per_customer(y_true, targeted, margin)
    np.testing.assert_allclose(realized, np.array([10.0, -5.0, 0.0, 0.0]))

    # Expected profit formula: p * (lift_multiplier * M - discount_cost) - contact_cost
    # For M=120: net buyer gain = 0.25*120 - 15 = 15.0 -> breakeven p* = 5 / 15 = 1/3
    breakeven = cm.breakeven_probability(np.array([120.0, 40.0]))
    assert breakeven[0] == pytest.approx(1.0 / 3.0)
    assert np.isinf(breakeven[1])  # 0.25*40 - 15 = -5 < 0 -> never profitable

    expected_at_breakeven = cm.expected_profit_per_customer(
        np.array([1.0 / 3.0, 1.0]), np.array([120.0, 120.0])
    )
    assert expected_at_breakeven[0] == pytest.approx(0.0, abs=1e-12)
    assert expected_at_breakeven[1] == pytest.approx(10.0)

    # Margin extraction from (aov, avg_margin_rate), (revenue, margin_rate), and custom fn
    df_aov = pd.DataFrame({"aov": [100.0, 200.0], "avg_margin_rate": [0.30, 0.40]})
    np.testing.assert_allclose(cm.compute_expected_margin(df_aov), np.array([30.0, 80.0]))

    df_rev = pd.DataFrame({"revenue": [100.0, 200.0], "margin_rate": [0.30, 0.40]})
    np.testing.assert_allclose(cm.compute_expected_margin(df_rev), np.array([30.0, 80.0]))

    cm_custom = CostMatrix(
        contact_cost=2.0,
        discount_cost=5.0,
        lift_multiplier=0.5,
        expected_margin_fn=lambda d: np.full(len(d), 50.0),
    )
    np.testing.assert_allclose(cm_custom.compute_expected_margin(df_aov), np.array([50.0, 50.0]))


def test_threshold_sweep_optimality_and_unprofitable_abstention() -> None:
    # Margin=100, lift=0.5 -> TP profit = 50 - 5 - 10 = +35; FP profit = -5
    cm = CostMatrix(contact_cost=5.0, discount_cost=10.0, lift_multiplier=0.5)
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_prob = np.array([0.90, 0.75, 0.60, 0.40, 0.30, 0.20, 0.10, 0.05])
    margin = np.full(len(y_true), 100.0)

    sweep = sweep_profit_thresholds(y_true, y_prob, margin, cm)
    # Optimal policy targets exactly the 3 positives (p >= 0.60, < 0.61 -> profit = 3 * 35 = 105)
    assert sweep.best_metrics["net_profit"] == pytest.approx(105.0)
    assert sweep.best_metrics["targeted_count"] == 3
    assert sweep.best_metrics["true_positives"] == 3
    assert sweep.best_metrics["false_positives"] == 0
    assert 0.40 < sweep.optimal_threshold <= 0.60
    assert sweep.best_metrics["net_profit"] >= sweep.profit_curve["net_profit"].max() - 1e-12

    # Unprofitable campaign (contact_cost=100 > max possible gain) -> must abstain (target 0, profit 0)
    cm_unprofitable = CostMatrix(contact_cost=100.0, discount_cost=10.0, lift_multiplier=0.25)
    sweep_abstain = sweep_profit_thresholds(y_true, y_prob, margin, cm_unprofitable)
    assert sweep_abstain.optimal_threshold > 1.0
    assert sweep_abstain.best_metrics["targeted_count"] == 0
    assert sweep_abstain.best_metrics["net_profit"] == pytest.approx(0.0)


def test_compare_profit_policies_uses_val_threshold_on_test() -> None:
    cm = CostMatrix(contact_cost=5.0, discount_cost=10.0, lift_multiplier=0.5)
    val_df = pd.DataFrame({"aov": [200.0] * 6, "avg_margin_rate": [0.5] * 6})
    test_df = pd.DataFrame({"aov": [200.0] * 6, "avg_margin_rate": [0.5] * 6})
    y_val = np.array([1, 1, 1, 0, 0, 0])
    y_test = np.array([1, 1, 0, 0, 0, 0])

    # Good model separates cleanly; weak model scores flat
    good_val = np.array([0.90, 0.80, 0.70, 0.20, 0.15, 0.10])
    good_test = np.array([0.85, 0.75, 0.25, 0.20, 0.10, 0.05])
    weak_val = np.array([0.40, 0.35, 0.30, 0.45, 0.50, 0.55])
    weak_test = np.array([0.30, 0.35, 0.55, 0.50, 0.45, 0.40])

    comp = compare_profit_policies(
        val_df,
        test_df,
        y_val,
        y_test,
        {"weak": (weak_val, weak_test), "good": (good_val, good_test)},
        cm,
    )
    tbl = comp.comparison_table.set_index("policy")
    assert set(tbl.index) == {"target_none", "target_all", "weak", "good"}
    assert tbl.loc["target_none", "test_net_profit"] == pytest.approx(0.0)

    # Verify exact test evaluation using the validation-selected threshold
    good_val_thr = float(tbl.loc["good", "val_threshold"])
    expected_test = evaluate_policy_at_threshold(
        y_test, good_test, cm.compute_expected_margin(test_df), cm, good_val_thr
    )
    assert tbl.loc["good", "test_net_profit"] == pytest.approx(expected_test["net_profit"])
    assert tbl.loc["good", "test_net_profit"] > tbl.loc["target_all", "test_net_profit"]

    sens = run_cost_sensitivity_analysis(
        val_df,
        test_df,
        y_val,
        y_test,
        {"good": (good_val, good_test)},
        [
            CostMatrix(contact_cost=2.0, discount_cost=5.0, lift_multiplier=0.5, name="low"),
            CostMatrix(contact_cost=10.0, discount_cost=15.0, lift_multiplier=0.5, name="high"),
        ],
        champion_policy_name="good",
    )
    assert list(sens["scenario"]) == ["low", "high"]
    assert sens.loc[0, "champion_test_profit"] > sens.loc[1, "champion_test_profit"]


def test_shap_global_importance_and_customer_reason_codes_schema() -> None:
    rng = np.random.default_rng(42)
    n = 120
    X = pd.DataFrame(
        {
            "recency_days": rng.uniform(0.0, 120.0, size=n),
            "frequency": rng.integers(1, 15, size=n).astype(float),
            "monetary": rng.uniform(50.0, 2000.0, size=n),
            "interpurchase_mean_days": np.where(rng.random(n) < 0.25, np.nan, rng.uniform(5, 60, n)),
        }
    )
    logits = -0.04 * X["recency_days"] + 0.25 * X["frequency"] + 0.0005 * X["monetary"] - 0.5
    y = (logits > np.median(logits)).astype(int).to_numpy()
    cols = list(X.columns)

    # Test both raw LGBMClassifier and CalibratedClassifierCV(XGBClassifier)
    lgb = LGBMClassifier(n_estimators=20, random_state=42, n_jobs=1, verbosity=-1).fit(X, y)
    cal_xgb = CalibratedClassifierCV(
        XGBClassifier(n_estimators=20, random_state=42, n_jobs=1), cv=2
    ).fit(X, y)

    for model in (lgb, cal_xgb):
        shap_res = compute_shap_explanations(model, X, feature_columns=cols, max_samples=25, seed=42)
        assert shap_res.shap_values.shape == (25, len(cols))

        global_imp = get_global_feature_importance(shap_res)
        assert list(global_imp.columns) == [
            "rank",
            "feature",
            "mean_abs_shap",
            "mean_shap",
            "std_shap",
            "importance_share",
        ]
        assert global_imp["mean_abs_shap"].is_monotonic_decreasing
        assert global_imp["importance_share"].sum() == pytest.approx(1.0)

        probs = model.predict_proba(shap_res.features_df)[:, 1]
        cust_ids = [f"CUST_{i}" for i in range(len(shap_res.features_df))]
        reasons_list = get_customer_reason_codes(
            shap_res,
            customer_ids=cust_ids,
            predicted_probs=probs,
            top_k=3,
        )
        assert len(reasons_list) == 25

        # Strictly RFC-8259 JSON-serializable (no NaN tokens)
        serialized = json.dumps(reasons_list, allow_nan=False)
        assert isinstance(serialized, str)

        for entry in reasons_list:
            assert set(entry.keys()) == {"customer_id", "predicted_prob", "base_value", "reasons"}
            assert len(entry["reasons"]) == 3
            abs_impacts = [r["abs_shap_impact"] for r in entry["reasons"]]
            assert abs_impacts == sorted(abs_impacts, reverse=True)
            for reason in entry["reasons"]:
                assert set(reason.keys()) == {
                    "feature",
                    "value",
                    "shap_impact",
                    "abs_shap_impact",
                    "direction",
                }
                assert reason["feature"] in cols
                assert reason["direction"] in {
                    "increases_repeat_prob",
                    "decreases_repeat_prob",
                    "neutral",
                }
                if reason["shap_impact"] > 1e-12:
                    assert reason["direction"] == "increases_repeat_prob"
                elif reason["shap_impact"] < -1e-12:
                    assert reason["direction"] == "decreases_repeat_prob"


def test_psi_zero_drift_vs_shifted_drift_and_segment_slicing() -> None:
    rng = np.random.default_rng(42)
    ref_vals = rng.normal(loc=50.0, scale=10.0, size=2000)

    # Identical distributions -> exact zero PSI
    psi_zero = compute_psi(ref_vals, ref_vals.copy(), n_bins=10)
    assert psi_zero == pytest.approx(0.0, abs=1e-12)

    # Strong distribution shift (+25 = +2.5 std) -> significant drift (PSI >= 0.25)
    shifted_vals = rng.normal(loc=75.0, scale=10.0, size=2000)
    psi_shifted = compute_psi(ref_vals, shifted_vals, n_bins=10)
    assert psi_shifted >= 0.25

    ref_df = pd.DataFrame(
        {
            "recency_days": rng.uniform(0.0, 200.0, size=600),
            "monetary": rng.uniform(50.0, 1000.0, size=600),
            "aov": rng.uniform(50.0, 300.0, size=600),
            "avg_margin_rate": np.full(600, 0.35),
        }
    )
    cur_df = ref_df.copy()
    cur_df["recency_days"] = cur_df["recency_days"] + 150.0  # heavy shift on recency only

    drift_df = compute_feature_drift(
        ref_df,
        cur_df,
        feature_columns=["recency_days", "monetary"],
    )
    by_feat = drift_df.set_index("feature")
    assert by_feat.loc["recency_days", "psi"] >= 0.25
    assert by_feat.loc["recency_days", "psi_status"] == "significant_drift"
    assert bool(by_feat.loc["recency_days", "ks_drift_flag"]) is True
    assert by_feat.loc["monetary", "psi"] == pytest.approx(0.0, abs=1e-12)
    assert by_feat.loc["monetary", "psi_status"] == "stable"

    # Score & positive-rate drift check
    ref_probs = np.clip(rng.beta(2, 8, size=500), 0.01, 0.99)
    cur_probs = np.clip(ref_probs + 0.01, 0.01, 0.99)
    ref_y = (rng.random(500) < 0.18).astype(int)
    cur_y = (rng.random(500) < 0.28).astype(int)
    score_drift = compute_score_drift(
        ref_probs, cur_probs, reference_labels=ref_y, current_labels=cur_y
    )
    assert score_drift["positive_rate_shift"] == pytest.approx(
        float(cur_y.mean() - ref_y.mean())
    )
    assert score_drift["cur_calibration_gap"] == pytest.approx(
        float(cur_y.mean() - cur_probs.mean())
    )

    # Segment slices must partition total customers and total net profit exactly per dimension
    cm = CostMatrix(contact_cost=4.0, discount_cost=10.0, lift_multiplier=0.30)
    y_seg = (cur_df["monetary"] > 500.0).astype(int).to_numpy()
    p_seg = np.clip(cur_df["monetary"].to_numpy() / 1200.0, 0.05, 0.95)
    slices = compute_segment_slices(
        cur_df, y_seg, p_seg, cm, threshold=0.45, reference_df=ref_df
    )
    overall = evaluate_policy_at_threshold(
        y_seg, p_seg, cm.compute_expected_margin(cur_df), cm, threshold=0.45
    )
    for dim in ("recency_tier", "monetary_tier"):
        sub = slices.loc[slices["slice_dimension"] == dim]
        assert int(sub["n_customers"].sum()) == len(cur_df)
        assert float(sub["net_profit"].sum()) == pytest.approx(overall["net_profit"])


def test_run_phase3_cli_offline_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tx = generate_synthetic_transactions(n_customers=260, seed=42)
    tx_path = save_transactions(tx, tmp_path / "sample.parquet")
    splits = make_chronological_splits(
        tx,
        horizon_days=30,
        min_history_days=90,
        n_val_cutoffs=2,
        n_test_cutoffs=2,
    )

    phase2_dir = tmp_path / "artifacts" / "phase2"
    phase3_dir = tmp_path / "artifacts" / "phase3"

    run_phase2_training(
        splits,
        model_families=("lightgbm",),
        n_trials=2,
        tune_metric="pr_auc",
        calibration_methods=("sigmoid",),
        cv_splits=2,
        seed=42,
        artifact_dir=phase2_dir,
        enable_mlflow=False,
    )

    exit_code = run_phase3_main(
        [
            "--input",
            str(tx_path),
            "--phase2-dir",
            str(phase2_dir),
            "--output-dir",
            str(phase3_dir),
            "--shap-max-samples",
            "80",
            "--top-k-reasons",
            "4",
        ]
    )
    assert exit_code == 0

    summary_path = phase3_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["phase"] == 3
    assert len(summary["profit_comparison"]) == 5
    assert len(summary["cost_sensitivity"]) == 3
    assert len(summary["global_shap_importance"]) == len(FEATURE_COLUMNS)
    assert len(summary["sample_customer_explanations"]) >= 1
    assert len(summary["feature_drift_trainval_to_test"]) == len(FEATURE_COLUMNS)
    assert len(summary["segment_slices_test"]) > 0

    stdout = capsys.readouterr().out
    assert "Test Profit Comparison" in stdout
    assert "Cost & Discount Sensitivity Analysis" in stdout
    assert "Top 10 Global SHAP Feature Drivers" in stdout
    assert "Sample Per-Customer SHAP Reason Codes" in stdout
    assert "Prediction-Score & Target Base-Rate Drift" in stdout
    assert "Segment-Level Test Profit & Performance Slices" in stdout
