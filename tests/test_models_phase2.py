"""Phase 2 unit tests: GBDT determinism, probability calibration, ECE, local manifest, and MLflow."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest

from scripts.fetch_real_data import (
    clean_and_aggregate_online_retail,
    fetch_and_prepare_online_retail,
)
from scripts.run_phase2 import main as run_phase2_main
from src.data.features import FEATURE_COLUMNS
from src.data.ingest import generate_synthetic_transactions
from src.data.splits import ChronologicalSplits, make_chronological_splits
from src.models.train_gbdt import (
    calibrate_and_evaluate_family,
    compute_expected_calibration_error,
    evaluate_calibrated_predictions,
    resolve_mlflow_tracking_uri,
    run_phase2_training,
    tune_gbdt_model,
)

EXPECTED_METRIC_KEYS = {
    "base_rate",
    "pr_auc",
    "roc_auc",
    "lift_at_10pct",
    "lift_at_20pct",
    "brier_score",
    "log_loss",
    "ece",
}


@pytest.fixture(scope="module")
def sample_splits() -> ChronologicalSplits:
    tx = generate_synthetic_transactions(n_customers=350, seed=42)
    return make_chronological_splits(
        tx,
        horizon_days=30,
        min_history_days=90,
        n_val_cutoffs=2,
        n_test_cutoffs=2,
    )


def test_ece_calculation_exact_and_bounded() -> None:
    # Perfectly calibrated predictions: bin [0.0, 0.5] has mean p=0.25 and acc=0.25;
    # bin (0.5, 1.0] has mean p=0.75 and acc=0.75 -> ECE == 0.0
    y_perfect = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    p_perfect = np.array([0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75])
    assert compute_expected_calibration_error(y_perfect, p_perfect, n_bins=2) == pytest.approx(0.0)

    # Maximally miscalibrated confident predictions -> ECE == 1.0
    y_wrong = np.array([0, 0, 1, 1])
    p_wrong = np.array([1.0, 1.0, 0.0, 0.0])
    assert compute_expected_calibration_error(y_wrong, p_wrong, n_bins=10) == pytest.approx(1.0)

    # Hand-calculated multi-bin uniform ECE:
    # Bin 0 [0.0, 0.5]: p=[0.1, 0.3] (mean=0.2), y=[0, 1] (acc=0.5) -> |0.5 - 0.2| = 0.3, weight=2/5
    # Bin 1 (0.5, 1.0]: p=[0.8, 0.9, 1.0] (mean=0.9), y=[1, 1, 0] (acc=2/3) -> |2/3 - 0.9| = 7/30, weight=3/5
    # ECE = (2/5)*0.3 + (3/5)*(7/30) = 0.12 + 0.14 = 0.26
    y_known = np.array([0, 1, 1, 1, 0])
    p_known = np.array([0.1, 0.3, 0.8, 0.9, 1.0])
    assert compute_expected_calibration_error(y_known, p_known, n_bins=2) == pytest.approx(0.26)

    q_ece = compute_expected_calibration_error(y_known, p_known, n_bins=2, strategy="quantile")
    assert 0.0 <= q_ece <= 1.0

    with pytest.raises(ValueError):
        compute_expected_calibration_error(y_known, np.array([0.1, 0.3, 0.8, 0.9, 1.2]))
    with pytest.raises(ValueError):
        compute_expected_calibration_error(y_known, p_known, n_bins=0)


def test_evaluate_calibrated_predictions_returns_full_metric_suite() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 0])
    y_prob = np.array([0.92, 0.81, 0.45, 0.35, 0.74, 0.22, 0.18, 0.10, 0.65, 0.05])
    metrics = evaluate_calibrated_predictions(y_true, y_prob)

    assert set(metrics.keys()) == EXPECTED_METRIC_KEYS
    for key, val in metrics.items():
        assert np.isfinite(val), f"Metric {key} is not finite"
    assert 0.0 <= metrics["ece"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0


@pytest.mark.parametrize("model_family", ["lightgbm", "xgboost"])
def test_gbdt_tuning_and_training_is_deterministic(
    sample_splits: ChronologicalSplits,
    model_family: str,
) -> None:
    params1, score1, est1 = tune_gbdt_model(
        model_family,
        sample_splits,
        n_trials=3,
        tune_metric="pr_auc",
        seed=42,
    )
    params2, score2, est2 = tune_gbdt_model(
        model_family,
        sample_splits,
        n_trials=3,
        tune_metric="pr_auc",
        seed=42,
    )

    assert params1 == params2
    assert score1 == pytest.approx(score2, abs=1e-12)

    X_test = sample_splits.test.loc[:, list(FEATURE_COLUMNS)]
    probs1 = est1.predict_proba(X_test)
    probs2 = est2.predict_proba(X_test)
    np.testing.assert_allclose(probs1, probs2, atol=1e-12)


def test_calibration_variants_bounds_and_selection(sample_splits: ChronologicalSplits) -> None:
    best_params, best_score, base_est = tune_gbdt_model(
        "lightgbm",
        sample_splits,
        n_trials=2,
        tune_metric="pr_auc",
        seed=42,
    )
    family_res = calibrate_and_evaluate_family(
        "lightgbm",
        base_est,
        best_params,
        best_score,
        sample_splits,
        calibration_methods=("sigmoid", "isotonic"),
        cv_splits=3,
        seed=42,
    )

    assert set(family_res.variants.keys()) == {"uncalibrated", "sigmoid", "isotonic"}
    X_test = sample_splits.test.loc[:, list(FEATURE_COLUMNS)]

    for variant_name, variant in family_res.variants.items():
        for probs, expected_len in (
            (variant.val_probabilities, len(sample_splits.val)),
            (variant.test_probabilities, len(sample_splits.test)),
        ):
            assert probs.shape == (expected_len,)
            assert np.isfinite(probs).all()
            assert (probs >= 0.0).all() and (probs <= 1.0).all()

        proba_2d = variant.estimator.predict_proba(X_test)
        assert proba_2d.shape == (len(sample_splits.test), 2)
        np.testing.assert_allclose(proba_2d.sum(axis=1), 1.0, atol=1e-9)

        assert set(variant.val_metrics.keys()) == EXPECTED_METRIC_KEYS
        assert set(variant.test_metrics.keys()) == EXPECTED_METRIC_KEYS
        assert variant.test_metrics["roc_auc"] > 0.70, f"{variant_name} ROC-AUC unexpectedly low"

    # Best calibration method must match validation Brier selection (never peeking at test)
    expected_best = min(
        family_res.variants.keys(),
        key=lambda m: (
            family_res.variants[m].val_metrics["brier_score"],
            family_res.variants[m].val_metrics["log_loss"],
            -family_res.variants[m].val_metrics["pr_auc"],
        ),
    )
    assert family_res.best_calibration_method == expected_best


def test_resolve_mlflow_tracking_uri_local_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")
    uri = resolve_mlflow_tracking_uri()
    assert uri.startswith("sqlite:///")
    assert uri.endswith("mlflow.db")


def test_phase2_mlflow_and_artifact_manifest_without_network(
    sample_splits: ChronologicalSplits,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    artifact_dir = tmp_path / "artifacts" / "phase2"

    results = run_phase2_training(
        sample_splits,
        model_families=("lightgbm", "xgboost"),
        n_trials=2,
        tune_metric="pr_auc",
        calibration_methods=("sigmoid", "isotonic"),
        cv_splits=3,
        seed=42,
        artifact_dir=artifact_dir,
        experiment_name="test-phase2-local",
        enable_mlflow=True,
    )

    # Verify local artifacts and manifest
    assert results.manifest_path.is_file()
    best_model_path = artifact_dir / "best_model.joblib"
    best_base_path = artifact_dir / "best_base_model.joblib"
    assert best_model_path.is_file()
    assert best_base_path.is_file()

    manifest = json.loads(results.manifest_path.read_text(encoding="utf-8"))
    assert manifest["phase"] == 2
    assert manifest["feature_columns"] == list(FEATURE_COLUMNS)
    assert manifest["best_model"]["model_family"] == results.best_model_family
    assert manifest["best_model"]["calibration_method"] == results.best_calibration_method
    assert set(manifest["models"].keys()) == {"lightgbm", "xgboost"}
    assert set(manifest["baselines"].keys()) == {"rfm_rule", "logistic_regression"}
    for family in ("lightgbm", "xgboost"):
        assert set(manifest["models"][family]["variants"].keys()) == {
            "uncalibrated",
            "sigmoid",
            "isotonic",
        }

    # Verify persisted joblib model reproduces exact predictions
    loaded_best = joblib.load(best_model_path)
    X_test = sample_splits.test.loc[:, list(FEATURE_COLUMNS)]
    np.testing.assert_allclose(
        loaded_best.predict_proba(X_test)[:, 1],
        results.champion.test_probabilities,
        atol=1e-12,
    )

    # Verify MLflow local SQLite tracking logged parent + child runs, params, metrics, and artifacts
    assert results.mlflow_parent_run_id is not None
    assert set(results.mlflow_child_run_ids.keys()) == {"lightgbm", "xgboost"}

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    parent_run = client.get_run(results.mlflow_parent_run_id)
    assert parent_run.data.params["best_model_family"] == results.best_model_family
    assert parent_run.data.params["best_calibration_method"] == results.best_calibration_method
    assert "best_val_pr_auc" in parent_run.data.metrics
    assert "best_test_ece" in parent_run.data.metrics
    assert "baseline_logistic_regression_test_pr_auc" in parent_run.data.metrics

    manifest_artifacts = client.list_artifacts(results.mlflow_parent_run_id, path="manifest")
    assert any(a.path == "manifest/manifest.json" for a in manifest_artifacts)

    for family, child_id in results.mlflow_child_run_ids.items():
        child_run = client.get_run(child_id)
        assert child_run.data.params["model_family"] == family
        assert "val_uncalibrated_pr_auc" in child_run.data.metrics
        assert "test_sigmoid_ece" in child_run.data.metrics
        assert "test_isotonic_brier_score" in child_run.data.metrics


def test_run_phase2_cli_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'cli_mlflow.db').resolve()}"
    artifact_dir = tmp_path / "cli_artifacts"

    exit_code = run_phase2_main(
        [
            "--n-customers",
            "300",
            "--seed",
            "42",
            "--n-trials",
            "2",
            "--artifact-dir",
            str(artifact_dir),
            "--mlflow-tracking-uri",
            tracking_uri,
            "--experiment-name",
            "test-phase2-cli",
        ]
    )
    assert exit_code == 0
    assert (artifact_dir / "manifest.json").is_file()
    assert (artifact_dir / "best_model.joblib").is_file()

    stdout = capsys.readouterr().out
    assert "Uncalibrated vs. Calibrated GBDT Comparison" in stdout
    assert "Phase 2 GBDTs vs. Phase 1 Baselines" in stdout
    assert "Selected Champion:" in stdout
    assert "baseline:logistic_regression" in stdout
    assert "gbdt:lightgbm" in stdout
    assert "gbdt:xgboost" in stdout


def test_online_retail_cleaning_and_excel_aggregation_offline(tmp_path: Path) -> None:
    """Verify Online Retail II workbook parsing, dedup, cancellation removal, and order aggregation offline."""
    sheet1 = pd.DataFrame(
        [
            # Valid 2-line order for Customer 13085 (stored as float like Excel)
            ("536365", "85123A", "ITEM A", 2, "2010-12-01 08:26:00", 10.50, 13085.0, "UK"),
            ("536365", "71053", "ITEM B", 1, "2010-12-01 08:26:00", 4.00, 13085.0, "UK"),
            # Cancellation invoice starting with 'C' -> must be dropped
            ("C536379", "D", "Discount", -1, "2010-12-01 09:41:00", 27.50, 13085.0, "UK"),
            # Missing Customer ID -> must be dropped
            ("536414", "22139", "NO CUST", 5, "2010-12-01 11:52:00", 3.00, None, "UK"),
            # Non-positive price/quantity -> must be dropped
            ("536415", "22140", "ZERO PRICE", 3, "2010-12-01 12:00:00", 0.0, 14000.0, "UK"),
        ],
        columns=[
            "Invoice",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Customer ID",
            "Country",
        ],
    )
    sheet2 = pd.DataFrame(
        [
            # Exact duplicate of sheet1 line (simulates UCI Dec 1-9, 2010 sheet overlap -> deduped!)
            ("536365", "85123A", "ITEM A", 2, "2010-12-01 08:26:00", 10.50, 13085.0, "UK"),
            # New valid repeat order for Customer 13085
            ("536999", "22423", "ITEM C", 3, "2010-12-15 14:10:00", 12.00, 13085.0, "UK"),
        ],
        columns=sheet1.columns,
    )

    raw_xlsx = tmp_path / "online_retail_II.xlsx"
    with pd.ExcelWriter(raw_xlsx, engine="openpyxl") as writer:
        sheet1.to_excel(writer, sheet_name="Year 2009-2010", index=False)
        sheet2.to_excel(writer, sheet_name="Year 2010-2011", index=False)

    out_parquet = tmp_path / "online_retail_ii.parquet"
    orders, saved_path = fetch_and_prepare_online_retail(
        raw_path=raw_xlsx,
        output_path=out_parquet,
        default_margin_rate=0.35,
        skip_download=True,
    )

    assert saved_path == out_parquet and out_parquet.is_file()
    assert list(orders.columns) == ["customer_id", "order_id", "order_ts", "revenue", "margin_rate"]
    assert len(orders) == 2
    assert list(orders["customer_id"]) == ["13085", "13085"]
    assert list(orders["order_id"]) == ["536365", "536999"]
    # Order 536365: 2*10.50 + 1*4.00 = 25.00 (cross-sheet duplicate NOT double counted!)
    assert orders.loc[orders["order_id"] == "536365", "revenue"].iloc[0] == pytest.approx(25.0)
    # Order 536999: 3*12.00 = 36.00
    assert orders.loc[orders["order_id"] == "536999", "revenue"].iloc[0] == pytest.approx(36.0)
    assert (orders["margin_rate"] == 0.35).all()

    # Also verify UnitPrice / InvoiceNo / CustomerID alias support directly
    aliased_df = pd.DataFrame(
        [("INV_1", 2, "2024-01-01 10:00:00", 15.0, "C_01")],
        columns=["InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"],
    )
    cleaned_alias = clean_and_aggregate_online_retail(aliased_df, default_margin_rate=0.40)
    assert len(cleaned_alias) == 1
    assert cleaned_alias.iloc[0]["revenue"] == pytest.approx(30.0)
    assert cleaned_alias.iloc[0]["margin_rate"] == pytest.approx(0.40)
