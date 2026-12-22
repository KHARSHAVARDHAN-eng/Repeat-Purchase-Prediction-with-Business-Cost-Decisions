"""Phase 1 unit tests: ingestion, zero-leakage cutoff features, chronological splits, and baselines."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV

from scripts.run_phase1 import main as run_phase1_main
from src.data.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_feature_snapshot,
)
from src.data.ingest import (
    REQUIRED_COLUMNS,
    generate_synthetic_transactions,
    load_transactions,
    save_transactions,
)
from src.data.splits import (
    SplitCutoffs,
    make_chronological_splits,
    validate_split_cutoffs,
)
from src.models.baseline import (
    RFMRuleBaseline,
    build_logistic_baseline_pipeline,
    compute_lift_at_top_fraction,
    evaluate_binary_predictions,
    fit_and_evaluate_baselines,
)


def _handcrafted_transactions() -> pd.DataFrame:
    """Small deterministic dataset with explicit boundary timestamps around 2025-03-01."""
    return pd.DataFrame(
        [
            # Customer A: 3 historical orders (including exact as_of_date) + 1 order inside horizon
            ("C_A", "O1", "2025-01-01T00:00:00Z", 100.0, 0.40),
            ("C_A", "O2", "2025-01-11T00:00:00Z", 150.0, 0.50),
            ("C_A", "O3", "2025-03-01T00:00:00Z", 200.0, 0.30),  # exact as_of_date -> feature, not target
            ("C_A", "O4", "2025-03-15T00:00:00Z", 300.0, 0.45),  # strictly after as_of, within 30d -> target=1
            # Customer B: 1 historical order + 1 order strictly AFTER horizon end (day 30 + 1 sec)
            ("C_B", "O5", "2025-02-15T00:00:00Z", 80.0, 0.25),
            ("C_B", "O6", "2025-03-31T00:00:01Z", 999.0, 0.90),  # outside 30d horizon -> target=0
            # Customer C: 1 historical order + 1 order at EXACT horizon end (as_of + 30d)
            ("C_C", "O7", "2025-02-01T00:00:00Z", 50.0, 0.35),
            ("C_C", "O8", "2025-03-31T00:00:00Z", 60.0, 0.35),   # exact horizon end -> target=1
            # Customer D: first order strictly AFTER as_of_date -> MUST NOT appear in snapshot
            ("C_D", "O9", "2025-03-01T00:00:01Z", 120.0, 0.40),
        ],
        columns=list(REQUIRED_COLUMNS),
    )


def test_synthetic_generator_is_deterministic_and_valid() -> None:
    df1 = generate_synthetic_transactions(n_customers=150, seed=123)
    df2 = generate_synthetic_transactions(n_customers=150, seed=123)
    df3 = generate_synthetic_transactions(n_customers=150, seed=999)

    pd.testing.assert_frame_equal(df1, df2)
    assert not df1["revenue"].equals(df3["revenue"])

    assert list(df1.columns) == list(REQUIRED_COLUMNS)
    assert len(df1) > 150
    assert df1["order_id"].is_unique
    assert (df1["revenue"] > 0).all()
    assert df1["margin_rate"].between(0.0, 1.0).all()
    assert df1["order_ts"].is_monotonic_increasing


def test_csv_and_parquet_loaders_support_real_export_mapping(tmp_path: Path) -> None:
    sample = generate_synthetic_transactions(n_customers=40, seed=7)

    parquet_path = save_transactions(sample, tmp_path / "orders.parquet")
    loaded_parquet = load_transactions(parquet_path)
    pd.testing.assert_frame_equal(sample, loaded_parquet)

    csv_path = save_transactions(sample, tmp_path / "orders.csv")
    loaded_csv = load_transactions(csv_path)
    pd.testing.assert_frame_equal(sample, loaded_csv)

    # Simulate an external export with renamed columns, missing margin_rate, and a return row
    external_df = sample.rename(
        columns={
            "customer_id": "CustomerID",
            "order_id": "InvoiceNo",
            "order_ts": "InvoiceDate",
            "revenue": "LineTotal",
        }
    ).drop(columns=["margin_rate"])
    return_row = pd.DataFrame(
        [
            {
                "CustomerID": "CUST_RETURN",
                "InvoiceNo": "ORD_RETURN",
                "InvoiceDate": "2024-06-01T12:00:00Z",
                "LineTotal": -25.0,
            }
        ]
    )
    external_csv = tmp_path / "real_export.csv"
    pd.concat([external_df, return_row], ignore_index=True).to_csv(external_csv, index=False)

    loaded_external = load_transactions(
        external_csv,
        column_mapping={
            "CustomerID": "customer_id",
            "InvoiceNo": "order_id",
            "InvoiceDate": "order_ts",
            "LineTotal": "revenue",
        },
        default_margin_rate=0.35,
        drop_non_positive_revenue=True,
    )
    assert len(loaded_external) == len(sample)
    assert (loaded_external["margin_rate"] == 0.35).all()
    assert "CUST_RETURN" not in set(loaded_external["customer_id"])


def test_zero_leakage_cutoff_boundaries_and_feature_math() -> None:
    tx = _handcrafted_transactions()
    snap = build_feature_snapshot(tx, as_of_date="2025-03-01T00:00:00Z", horizon_days=30)

    # Customer D first ordered 1 second AFTER as_of_date and must be excluded
    assert list(snap["customer_id"]) == ["C_A", "C_B", "C_C"]

    row_a = snap.loc[snap["customer_id"] == "C_A"].iloc[0]
    row_b = snap.loc[snap["customer_id"] == "C_B"].iloc[0]
    row_c = snap.loc[snap["customer_id"] == "C_C"].iloc[0]

    # Exact target boundaries: strictly after as_of_date and <= as_of_date + 30d
    assert row_a[TARGET_COLUMN] == 1
    assert row_b[TARGET_COLUMN] == 0  # order at day 30 + 1 sec is outside horizon
    assert row_c[TARGET_COLUMN] == 1  # order at exact day 30 is inside horizon

    # Verify Customer A feature math uses ONLY orders <= 2025-03-01 (O1, O2, O3)
    assert row_a["recency_days"] == pytest.approx(0.0)
    assert row_a["tenure_days"] == pytest.approx(59.0)  # Jan 1 -> Mar 1 (non-leap 2025)
    assert row_a["frequency"] == 3
    assert row_a["monetary"] == pytest.approx(450.0)  # 100 + 150 + 200 (excludes O4=300)
    assert row_a["aov"] == pytest.approx(150.0)
    # Gaps between O1(Jan 1)->O2(Jan 11)=10d and O2(Jan 11)->O3(Mar 1)=49d
    assert row_a["interpurchase_mean_days"] == pytest.approx(29.5)
    assert row_a["interpurchase_min_days"] == pytest.approx(10.0)
    assert row_a["interpurchase_max_days"] == pytest.approx(49.0)
    assert row_a["last_interpurchase_days"] == pytest.approx(49.0)

    # Single-order customer B has NaN inter-purchase stats and no leakage from O6=999
    assert row_b["frequency"] == 1
    assert row_b["monetary"] == pytest.approx(80.0)
    assert row_b["recency_days"] == pytest.approx(14.0)
    assert pd.isna(row_b["interpurchase_mean_days"])
    assert pd.isna(row_b["recency_to_interpurchase_ratio"])


def test_features_are_invariant_to_arbitrary_future_mutations() -> None:
    """Mutating or injecting orders strictly after as_of_date must not alter any feature value."""
    tx = generate_synthetic_transactions(n_customers=200, seed=42)
    as_of = pd.Timestamp("2025-01-15T00:00:00Z")

    snap_original = build_feature_snapshot(tx, as_of_date=as_of, horizon_days=30, include_target=False)

    tx_mutated = tx.copy()
    future_mask = tx_mutated["order_ts"] > as_of
    assert future_mask.any()
    tx_mutated.loc[future_mask, "revenue"] *= 1000.0
    tx_mutated.loc[future_mask, "margin_rate"] = 0.99

    # Inject brand-new future orders for existing and brand-new customers
    injected = pd.DataFrame(
        [
            ("CUST_00001", "ORD_FUTURE_1", "2025-01-15T00:00:01Z", 50000.0, 0.95),
            ("CUST_BRAND_NEW", "ORD_FUTURE_2", "2025-01-16T00:00:00Z", 9999.0, 0.85),
        ],
        columns=list(REQUIRED_COLUMNS),
    )
    tx_mutated = pd.concat([tx_mutated, injected], ignore_index=True)

    snap_mutated = build_feature_snapshot(
        tx_mutated, as_of_date=as_of, horizon_days=30, include_target=False
    )

    pd.testing.assert_frame_equal(snap_original, snap_mutated)


def test_chronological_splits_enforce_ordering_and_horizon_embargo() -> None:
    tx = generate_synthetic_transactions(n_customers=300, seed=42)
    horizon_days = 30
    splits = make_chronological_splits(
        tx,
        horizon_days=horizon_days,
        min_history_days=90,
        n_val_cutoffs=2,
        n_test_cutoffs=2,
    )

    horizon = timedelta(days=horizon_days)
    assert len(splits.train) > 0
    assert len(splits.val) > 0
    assert len(splits.test) > 0

    # Strict chronological ordering within each split
    assert splits.train["as_of_date"].is_monotonic_increasing
    assert splits.val["as_of_date"].is_monotonic_increasing
    assert splits.test["as_of_date"].is_monotonic_increasing

    # Strict horizon embargo across train -> val -> test -> max observed timestamp
    assert splits.train["as_of_date"].max() + horizon <= splits.val["as_of_date"].min()
    assert splits.val["as_of_date"].max() + horizon <= splits.test["as_of_date"].min()
    assert splits.test["as_of_date"].max() + horizon <= tx["order_ts"].max()


def test_validate_split_cutoffs_rejects_overlapping_horizons() -> None:
    bad_cutoffs = SplitCutoffs(
        train=(pd.Timestamp("2025-01-01T00:00:00Z"),),
        val=(pd.Timestamp("2025-01-15T00:00:00Z"),),  # overlaps 30-day train target horizon
        test=(pd.Timestamp("2025-03-01T00:00:00Z"),),
        horizon_days=30,
    )
    with pytest.raises(ValueError, match="Leakage violation"):
        validate_split_cutoffs(bad_cutoffs)


def test_evaluate_binary_predictions_exact_metrics() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.95, 0.85, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05])

    metrics = evaluate_binary_predictions(y_true, y_prob)
    assert metrics["base_rate"] == pytest.approx(0.20)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["lift_at_10pct"] == pytest.approx(5.0)
    assert metrics["lift_at_20pct"] == pytest.approx(5.0)
    assert compute_lift_at_top_fraction(y_true, y_prob, top_frac=0.50) == pytest.approx(2.0)


def test_baselines_produce_calibrated_ready_probabilities_and_strong_signal() -> None:
    tx = generate_synthetic_transactions(n_customers=600, seed=42)
    splits = make_chronological_splits(
        tx,
        horizon_days=30,
        min_history_days=90,
        n_val_cutoffs=2,
        n_test_cutoffs=2,
    )

    results = fit_and_evaluate_baselines(splits, random_state=42)
    assert set(results.keys()) == {"rfm_rule", "logistic_regression"}

    for model_name, eval_res in results.items():
        for probs, expected_len in (
            (eval_res.val_probabilities, len(splits.val)),
            (eval_res.test_probabilities, len(splits.test)),
        ):
            assert probs.shape == (expected_len,)
            assert np.isfinite(probs).all()
            assert (probs >= 0.0).all() and (probs <= 1.0).all()

        # Verify 2-column predict_proba rows sum to 1 and are compatible with calibration
        proba_2d = eval_res.estimator.predict_proba(splits.test.loc[:, list(FEATURE_COLUMNS)])
        assert proba_2d.shape == (len(splits.test), 2)
        np.testing.assert_allclose(proba_2d.sum(axis=1), 1.0, atol=1e-9)

        # Held-out ranking quality must beat random on synthetic signal
        for split_metrics in (eval_res.val_metrics, eval_res.test_metrics):
            assert split_metrics["roc_auc"] > 0.65, f"{model_name} ROC-AUC too low"
            assert split_metrics["pr_auc"] > split_metrics["base_rate"] * 1.25
            assert split_metrics["lift_at_10pct"] > 1.30

    # Verify both baseline estimators plug directly into sklearn CalibratedClassifierCV
    X_train = splits.train.loc[:, list(FEATURE_COLUMNS)]
    y_train = splits.train[TARGET_COLUMN].to_numpy(dtype=int)
    X_val = splits.val.loc[:, list(FEATURE_COLUMNS)]

    for estimator in (RFMRuleBaseline(), build_logistic_baseline_pipeline()):
        calibrated = CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train)
        cal_probs = calibrated.predict_proba(X_val)
        assert cal_probs.shape == (len(X_val), 2)
        assert np.isfinite(cal_probs).all()
        np.testing.assert_allclose(cal_probs.sum(axis=1), 1.0, atol=1e-9)


def test_run_phase1_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = run_phase1_main(["--n-customers", "250", "--seed", "42"])
    assert exit_code == 0

    stdout = capsys.readouterr().out
    assert "Chronological Split Summary" in stdout
    assert "Baseline Evaluation Metrics" in stdout
    assert "rfm_rule" in stdout
    assert "logistic_regression" in stdout
