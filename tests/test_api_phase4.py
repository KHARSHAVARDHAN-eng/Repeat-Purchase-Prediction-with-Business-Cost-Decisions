"""Phase 4 unit tests: FastAPI /health, /score (with SHAP), /drift-check, and 503 handling."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import PROJECT_ROOT
from src.data.ingest import generate_synthetic_transactions
from src.data.splits import make_chronological_splits
from src.models.train_gbdt import run_phase2_training


@pytest.fixture(scope="module")
def trained_artifact_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Train a compact offline Phase 2 bundle and Phase 3 summary into a temp directory."""
    root = tmp_path_factory.mktemp("phase4_api")
    phase2_dir = root / "phase2"
    phase3_dir = root / "phase3"
    phase3_dir.mkdir(parents=True, exist_ok=True)

    tx = generate_synthetic_transactions(n_customers=260, seed=42)
    splits = make_chronological_splits(
        tx,
        horizon_days=30,
        min_history_days=90,
        n_val_cutoffs=2,
        n_test_cutoffs=2,
    )
    results = run_phase2_training(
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

    # Write a minimal Phase 3 summary with a known val_optimal_threshold
    (phase3_dir / "summary.json").write_text(
        json.dumps(
            {
                "phase": 3,
                "champion": {
                    "model_family": results.best_model_family,
                    "calibration_method": results.best_calibration_method,
                    "val_optimal_threshold": 0.22,
                },
            }
        ),
        encoding="utf-8",
    )
    return phase2_dir, phase3_dir


def _sample_customers_payload() -> list[dict]:
    return [
        {
            "customer_id": "CUST_ACTIVE",
            "recency_days": 4.0,
            "tenure_days": 320.0,
            "frequency": 20,
            "monetary": 6000.0,
            "aov": 300.0,
            "revenue_std": 50.0,
            "avg_margin_rate": 0.35,
            "orders_last_30d": 2,
            "orders_last_90d": 6,
            "revenue_last_90d": 1800.0,
            "interpurchase_mean_days": 15.0,
            "interpurchase_std_days": 4.0,
            "interpurchase_min_days": 6.0,
            "interpurchase_max_days": 28.0,
            "last_interpurchase_days": 12.0,
            "recency_to_interpurchase_ratio": 0.27,
        },
        {
            "customer_id": "CUST_SINGLE_DORMANT",
            "recency_days": 380.0,
            "tenure_days": 380.0,
            "frequency": 1,
            "monetary": 40.0,
            "aov": 40.0,
            "revenue_std": 0.0,
            "avg_margin_rate": 0.35,
            "orders_last_30d": 0,
            "orders_last_90d": 0,
            "revenue_last_90d": 0.0,
            "interpurchase_mean_days": None,
            "interpurchase_std_days": None,
            "interpurchase_min_days": None,
            "interpurchase_max_days": None,
            "last_interpurchase_days": None,
            "recency_to_interpurchase_ratio": None,
        },
    ]


def test_health_and_score_with_loaded_artifacts(trained_artifact_dirs: tuple[Path, Path]) -> None:
    phase2_dir, phase3_dir = trained_artifact_dirs
    app = create_app(phase2_dir=phase2_dir, phase3_dir=phase3_dir)

    with TestClient(app) as client:
        # 1. GET /health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["manifest_exists"] is True
        assert health["horizon_days"] == 30
        assert health["default_threshold"] == pytest.approx(0.22)
        assert health["champion"]["model_family"] == "lightgbm"
        assert health["champion"]["val_metrics"] is not None

        # 2. POST /score with default cost matrix (uses Phase 3 val-selected threshold)
        score_resp = client.post(
            "/score",
            json={"customers": _sample_customers_payload(), "top_k_reasons": 4},
        )
        assert score_resp.status_code == 200
        body = score_resp.json()
        assert body["model_family"] == "lightgbm"
        assert body["horizon_days"] == 30
        assert body["threshold_source"] == "phase3_val_optimal"
        assert body["threshold_used"] == pytest.approx(0.22)
        assert body["total_customers"] == 2
        assert len(body["results"]) == 2

        active_res, dormant_res = body["results"]
        assert active_res["customer_id"] == "CUST_ACTIVE"
        assert dormant_res["customer_id"] == "CUST_SINGLE_DORMANT"
        assert 0.0 <= active_res["repeat_probability"] <= 1.0
        assert 0.0 <= dormant_res["repeat_probability"] <= 1.0
        assert active_res["repeat_probability"] > dormant_res["repeat_probability"]

        # Verify expected net value formula for active customer:
        # expected_margin = 300 * 0.35 = 105; EV = p * (0.25 * 105 - 15) - 5
        assert active_res["expected_margin"] == pytest.approx(105.0)
        expected_ev = active_res["repeat_probability"] * (0.25 * 105.0 - 15.0) - 5.0
        assert active_res["expected_net_value"] == pytest.approx(expected_ev, abs=1e-6)

        # Verify SHAP reason codes schema and ordering
        for row in body["results"]:
            assert len(row["reasons"]) == 4
            abs_impacts = [r["abs_shap_impact"] for r in row["reasons"]]
            assert abs_impacts == sorted(abs_impacts, reverse=True)
            for reason in row["reasons"]:
                assert set(reason.keys()) == {
                    "feature",
                    "value",
                    "shap_impact",
                    "abs_shap_impact",
                    "direction",
                }
                assert reason["direction"] in {
                    "increases_repeat_prob",
                    "decreases_repeat_prob",
                    "neutral",
                }

        # 3. POST /score with strict cost_matrix override (unprofitable -> nobody targeted)
        strict_resp = client.post(
            "/score",
            json={
                "customers": _sample_customers_payload(),
                "cost_matrix": {
                    "contact_cost": 50.0,
                    "discount_cost": 40.0,
                    "lift_multiplier": 0.10,
                },
                "include_shap": False,
            },
        )
        assert strict_resp.status_code == 200
        strict_body = strict_resp.json()
        assert strict_body["threshold_source"] == "cost_matrix_breakeven"
        assert strict_body["targeted_count"] == 0
        assert all(not r["target_flag"] for r in strict_body["results"])
        assert all(r["reasons"] == [] for r in strict_body["results"])

        # 4. POST /score with explicit threshold_override
        thr_resp = client.post(
            "/score",
            json={
                "customers": _sample_customers_payload(),
                "threshold_override": 0.0,
                "include_shap": False,
            },
        )
        assert thr_resp.status_code == 200
        thr_body = thr_resp.json()
        assert thr_body["threshold_source"] == "request_override"
        assert thr_body["targeted_count"] == 2


def test_missing_artifacts_returns_degraded_health_and_503_on_score(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nonexistent_phase2"
    app = create_app(phase2_dir=missing_dir, phase3_dir=tmp_path / "nonexistent_phase3")

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "degraded"
        assert health["model_loaded"] is False
        assert health["manifest_exists"] is False
        assert health["champion"] is None
        assert health["detail"] is not None

        score_resp = client.post(
            "/score",
            json={"customers": _sample_customers_payload()},
        )
        assert score_resp.status_code == 503
        assert "artifacts" in score_resp.json()["detail"].lower()


def test_drift_check_endpoint_stable_shifted_and_validation(tmp_path: Path) -> None:
    # Drift endpoint must work even when model artifacts are absent
    app = create_app(phase2_dir=tmp_path / "missing_phase2")
    rng = np.random.default_rng(42)

    ref_recency = rng.uniform(0.0, 100.0, size=300).tolist()
    ref_monetary = rng.uniform(50.0, 800.0, size=300).tolist()
    ref_scores = np.clip(rng.beta(2, 8, size=300), 0.01, 0.99).tolist()
    ref_labels = [1 if i < 54 else 0 for i in range(300)]  # 18.0%

    with TestClient(app) as client:
        # 1. Identical distributions -> stable, PSI == 0.0
        stable_resp = client.post(
            "/drift-check",
            json={
                "reference_features": {"recency_days": ref_recency, "monetary": ref_monetary},
                "current_features": {"recency_days": ref_recency, "monetary": ref_monetary},
                "reference_scores": ref_scores,
                "current_scores": ref_scores,
                "reference_labels": ref_labels,
                "current_labels": ref_labels,
            },
        )
        assert stable_resp.status_code == 200
        stable = stable_resp.json()
        assert stable["overall_status"] == "stable"
        assert stable["any_ks_drift"] is False
        assert stable["score_drift"]["psi"] == pytest.approx(0.0, abs=1e-12)
        assert stable["score_drift"]["positive_rate_shift"] == pytest.approx(0.0, abs=1e-12)

        # 2. Shifted recency (+150d) and Q4 positive-rate shift (18% -> 26%)
        shifted_recency = [v + 150.0 for v in ref_recency]
        cur_labels = [1 if i < 78 else 0 for i in range(300)]  # 26.0%
        shifted_resp = client.post(
            "/drift-check",
            json={
                "reference_features": {"recency_days": ref_recency, "monetary": ref_monetary},
                "current_features": {"recency_days": shifted_recency, "monetary": ref_monetary},
                "reference_scores": ref_scores,
                "current_scores": ref_scores,
                "reference_labels": ref_labels,
                "current_labels": cur_labels,
            },
        )
        assert shifted_resp.status_code == 200
        shifted = shifted_resp.json()
        assert shifted["overall_status"] == "significant_drift"
        assert shifted["any_ks_drift"] is True

        by_feat = {item["feature"]: item for item in shifted["feature_drift"]}
        assert by_feat["recency_days"]["psi_status"] == "significant_drift"
        assert by_feat["recency_days"]["ks_drift_flag"] is True
        assert by_feat["monetary"]["psi_status"] == "stable"
        assert shifted["score_drift"]["positive_rate_shift"] == pytest.approx(0.08, abs=1e-6)

        # 3. Invalid empty payload -> 422
        bad_resp = client.post("/drift-check", json={})
        assert bad_resp.status_code == 422


def test_streamlit_demo_and_docker_files_valid() -> None:
    streamlit_file = PROJECT_ROOT / "app" / "streamlit_app.py"
    dockerfile = PROJECT_ROOT / "Dockerfile"
    compose_file = PROJECT_ROOT / "docker-compose.yml"
    dockerignore = PROJECT_ROOT / ".dockerignore"

    for path in (streamlit_file, dockerfile, compose_file, dockerignore):
        assert path.is_file(), f"Missing expected deployment file: {path}"

    # Verify Streamlit demo compiles cleanly with zero syntax errors
    py_compile.compile(str(streamlit_file), doraise=True)

    compose_text = compose_file.read_text(encoding="utf-8")
    assert "api:" in compose_text
    assert "streamlit:" in compose_text
    assert "postgres:" in compose_text
    assert "mlflow:" in compose_text
