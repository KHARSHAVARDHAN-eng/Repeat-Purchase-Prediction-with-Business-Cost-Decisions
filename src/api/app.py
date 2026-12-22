"""FastAPI service for repeat-purchase scoring, business-cost decisions, SHAP, and drift checks."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from sklearn.base import BaseEstimator

from src.api.schemas import (
    CostMatrixConfig,
    CustomerScoreResult,
    DriftCheckRequest,
    DriftCheckResponse,
    FeatureDriftItem,
    HealthResponse,
    ScoreDriftSummary,
    ScoreRequest,
    ScoreResponse,
    ShapReason,
)
from src.config import PROJECT_ROOT, load_settings
from src.data.features import FEATURE_COLUMNS
from src.decision.cost_engine import CostMatrix
from src.decision.explain import compute_shap_explanations, get_customer_reason_codes
from src.monitoring.drift import compute_feature_drift, compute_score_drift

DEFAULT_PHASE2_DIR: Path = PROJECT_ROOT / "artifacts" / "phase2"
DEFAULT_PHASE3_DIR: Path = PROJECT_ROOT / "artifacts" / "phase3"
DEFAULT_FALLBACK_THRESHOLD: float = 0.25

_SEVERITY_RANK: dict[str, int] = {
    "stable": 0,
    "moderate_drift": 1,
    "significant_drift": 2,
}


@dataclass(frozen=True)
class LoadedModelBundle:
    """In-memory champion model, base tree model for SHAP, manifest metadata, and threshold."""

    model: BaseEstimator
    base_model: BaseEstimator
    manifest: dict[str, Any]
    feature_columns: tuple[str, ...]
    model_family: str
    calibration_method: str
    horizon_days: int
    default_threshold: float
    threshold_source: str
    artifact_dir: Path


class ModelArtifactLoader:
    """Loads Phase 2 model artifacts and optional Phase 3 val-optimal threshold cleanly."""

    def __init__(
        self,
        phase2_dir: Path | None = None,
        phase3_dir: Path | None = None,
    ) -> None:
        env_p2 = os.environ.get("PHASE2_ARTIFACT_DIR")
        env_p3 = os.environ.get("PHASE3_ARTIFACT_DIR")
        self.phase2_dir = Path(phase2_dir or env_p2 or DEFAULT_PHASE2_DIR).resolve()
        self.phase3_dir = Path(phase3_dir or env_p3 or DEFAULT_PHASE3_DIR).resolve()

    def load(self) -> LoadedModelBundle:
        manifest_path = self.phase2_dir / "manifest.json"
        best_model_path = self.phase2_dir / "best_model.joblib"
        best_base_path = self.phase2_dir / "best_base_model.joblib"

        missing = [
            p.name for p in (manifest_path, best_model_path, best_base_path) if not p.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing Phase 2 artifact file(s) {missing} in {self.phase2_dir}. "
                "Run `uv run python scripts/run_phase2.py` to generate artifacts/phase2/."
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model = joblib.load(best_model_path)
        base_model = joblib.load(best_base_path)

        best_info = manifest.get("best_model", {})
        config_info = manifest.get("config", {})
        feature_columns = tuple(manifest.get("feature_columns", FEATURE_COLUMNS))
        horizon_days = int(config_info.get("horizon_days", load_settings().horizon_days))

        default_threshold = DEFAULT_FALLBACK_THRESHOLD
        threshold_source = "default"
        phase3_summary_path = self.phase3_dir / "summary.json"
        if phase3_summary_path.is_file():
            try:
                p3 = json.loads(phase3_summary_path.read_text(encoding="utf-8"))
                val_thr = p3.get("champion", {}).get("val_optimal_threshold")
                if val_thr is not None and np.isfinite(float(val_thr)):
                    default_threshold = float(val_thr)
                    threshold_source = "phase3_val_optimal"
            except (OSError, ValueError, KeyError, TypeError):
                pass

        return LoadedModelBundle(
            model=model,
            base_model=base_model,
            manifest=manifest,
            feature_columns=feature_columns,
            model_family=str(best_info.get("model_family", "unknown")),
            calibration_method=str(best_info.get("calibration_method", "unknown")),
            horizon_days=horizon_days,
            default_threshold=default_threshold,
            threshold_source=threshold_source,
            artifact_dir=self.phase2_dir,
        )


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _resolve_worst_status(statuses: list[str]) -> str:
    if not statuses:
        return "stable"
    return max(statuses, key=lambda s: _SEVERITY_RANK.get(s, 0))


def create_app(
    *,
    loader: Callable[[], LoadedModelBundle] | ModelArtifactLoader | None = None,
    phase2_dir: Path | None = None,
    phase3_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with injectable artifact loading."""
    if loader is None:
        artifact_loader: Callable[[], LoadedModelBundle] = ModelArtifactLoader(
            phase2_dir=phase2_dir,
            phase3_dir=phase3_dir,
        ).load
        resolved_dir = Path(
            phase2_dir or os.environ.get("PHASE2_ARTIFACT_DIR") or DEFAULT_PHASE2_DIR
        ).resolve()
    elif isinstance(loader, ModelArtifactLoader):
        artifact_loader = loader.load
        resolved_dir = loader.phase2_dir
    else:
        artifact_loader = loader
        resolved_dir = Path(phase2_dir or DEFAULT_PHASE2_DIR).resolve()

    state: dict[str, Any] = {
        "bundle": None,
        "load_error": None,
        "artifact_dir": resolved_dir,
        "initialized": False,
    }

    def _refresh_bundle() -> None:
        try:
            bundle = artifact_loader()
            state["bundle"] = bundle
            state["load_error"] = None
            state["artifact_dir"] = bundle.artifact_dir
        except Exception as exc:
            state["bundle"] = None
            state["load_error"] = str(exc)
        finally:
            state["initialized"] = True

    def _ensure_loaded() -> None:
        if not state["initialized"]:
            _refresh_bundle()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _refresh_bundle()
        yield

    app = FastAPI(
        title="Repeat-Purchase Prediction & Business-Cost Decision API",
        version="0.1.0",
        description=(
            "Calibrated repeat-purchase probability scoring, expected-profit targeting decisions, "
            "SHAP TreeExplainer reason codes, and PSI/KS drift monitoring."
        ),
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        _ensure_loaded()
        bundle: LoadedModelBundle | None = state["bundle"]
        settings = load_settings()
        artifact_dir = Path(state["artifact_dir"])
        manifest_exists = (artifact_dir / "manifest.json").is_file()

        if bundle is None:
            return HealthResponse(
                status="degraded",
                model_loaded=False,
                artifact_dir=str(artifact_dir),
                manifest_exists=manifest_exists,
                horizon_days=settings.horizon_days,
                default_threshold=None,
                champion=None,
                detail=state["load_error"] or "Model bundle not loaded.",
            )

        best_meta = bundle.manifest.get("best_model", {})
        return HealthResponse(
            status="ok",
            model_loaded=True,
            artifact_dir=str(bundle.artifact_dir),
            manifest_exists=True,
            horizon_days=bundle.horizon_days,
            default_threshold=bundle.default_threshold,
            champion={
                "model_family": bundle.model_family,
                "calibration_method": bundle.calibration_method,
                "created_at_utc": bundle.manifest.get("created_at_utc"),
                "val_metrics": best_meta.get("val_metrics"),
                "test_metrics": best_meta.get("test_metrics"),
            },
            detail=None,
        )

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        _ensure_loaded()
        bundle: LoadedModelBundle | None = state["bundle"]
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Scoring unavailable: champion model artifacts are not loaded. "
                    f"Reason: {state['load_error'] or 'artifacts/phase2/ missing'}. "
                    "Run `uv run python scripts/run_phase2.py` to generate model artifacts."
                ),
            )

        customer_ids = [c.customer_id for c in request.customers]
        feature_rows = [c.to_feature_dict() for c in request.customers]
        X = pd.DataFrame(feature_rows).loc[:, list(bundle.feature_columns)]

        probs = np.asarray(bundle.model.predict_proba(X)[:, 1], dtype=float)
        probs = np.clip(probs, 0.0, 1.0)

        cost_cfg = request.cost_matrix or CostMatrixConfig()
        cost_matrix = CostMatrix(
            contact_cost=cost_cfg.contact_cost,
            discount_cost=cost_cfg.discount_cost,
            lift_multiplier=cost_cfg.lift_multiplier,
            name="api_request",
        )
        expected_margins = cost_matrix.compute_expected_margin(X)
        expected_net_values = cost_matrix.expected_profit_per_customer(probs, expected_margins)
        breakevens = cost_matrix.breakeven_probability(expected_margins)

        # Resolve targeting threshold:
        # 1. Explicit threshold_override -> uniform threshold for all customers
        # 2. Custom cost_matrix without override -> per-customer break-even threshold (EV > 0)
        # 3. Default base cost_matrix -> Phase 3 val-selected optimal threshold
        if request.threshold_override is not None:
            response_threshold = float(request.threshold_override)
            threshold_source = "request_override"
            row_thresholds = np.full(len(X), response_threshold, dtype=float)
            target_flags = probs >= row_thresholds
        elif request.cost_matrix is not None:
            threshold_source = "cost_matrix_breakeven"
            row_thresholds = np.where(np.isfinite(breakevens), np.minimum(breakevens, 1.01), 1.01)
            finite_be = row_thresholds[row_thresholds <= 1.0]
            response_threshold = float(np.median(finite_be)) if len(finite_be) > 0 else 1.01
            target_flags = expected_net_values > 0.0
        else:
            response_threshold = float(bundle.default_threshold)
            threshold_source = (
                "phase3_val_optimal"
                if bundle.threshold_source == "phase3_val_optimal"
                else "default"
            )
            row_thresholds = np.full(len(X), response_threshold, dtype=float)
            target_flags = probs >= row_thresholds

        reasons_by_row: list[list[ShapReason]]
        if request.include_shap:
            shap_res = compute_shap_explanations(
                bundle.base_model,
                X,
                feature_columns=bundle.feature_columns,
            )
            raw_explanations = get_customer_reason_codes(
                shap_res,
                customer_ids=customer_ids,
                predicted_probs=probs,
                top_k=request.top_k_reasons,
            )
            reasons_by_row = [
                [ShapReason(**reason) for reason in entry["reasons"]]
                for entry in raw_explanations
            ]
        else:
            reasons_by_row = [[] for _ in range(len(X))]

        results: list[CustomerScoreResult] = []
        for idx in range(len(X)):
            be_val = float(breakevens[idx]) if np.isfinite(breakevens[idx]) else None
            results.append(
                CustomerScoreResult(
                    customer_id=customer_ids[idx],
                    repeat_probability=float(probs[idx]),
                    expected_margin=float(expected_margins[idx]),
                    expected_net_value=float(expected_net_values[idx]),
                    breakeven_probability=be_val,
                    threshold_used=float(row_thresholds[idx]),
                    target_flag=bool(target_flags[idx]),
                    reasons=reasons_by_row[idx],
                )
            )

        targeted_mask = np.asarray(target_flags, dtype=bool)
        total_targeted_ev = float(np.sum(expected_net_values[targeted_mask])) if targeted_mask.any() else 0.0

        return ScoreResponse(
            model_family=bundle.model_family,
            calibration_method=bundle.calibration_method,
            horizon_days=bundle.horizon_days,
            threshold_used=response_threshold,
            threshold_source=threshold_source,
            cost_matrix=cost_cfg,
            total_customers=len(results),
            targeted_count=int(np.sum(targeted_mask)),
            total_expected_net_value=total_targeted_ev,
            results=results,
        )

    @app.post("/drift-check", response_model=DriftCheckResponse)
    def drift_check(request: DriftCheckRequest) -> DriftCheckResponse:
        feature_items: list[FeatureDriftItem] = []
        statuses: list[str] = []
        any_ks = False

        if request.reference_features is not None and request.current_features is not None:
            common_cols = sorted(
                set(request.reference_features.keys()) & set(request.current_features.keys())
            )
            ref_df = pd.DataFrame({c: request.reference_features[c] for c in common_cols})
            cur_df = pd.DataFrame({c: request.current_features[c] for c in common_cols})
            drift_df = compute_feature_drift(
                ref_df,
                cur_df,
                feature_columns=common_cols,
                n_bins=request.n_bins,
                ks_alpha=request.ks_alpha,
            )
            for _, row in drift_df.iterrows():
                status = str(row["psi_status"])
                ks_flag = bool(row["ks_drift_flag"])
                statuses.append(status)
                any_ks = any_ks or ks_flag
                feature_items.append(
                    FeatureDriftItem(
                        feature=str(row["feature"]),
                        psi=float(row["psi"]),
                        psi_status=status,
                        ks_stat=float(row["ks_stat"]),
                        ks_pvalue=float(row["ks_pvalue"]),
                        ks_drift_flag=ks_flag,
                        ref_mean=_safe_float(row["ref_mean"]),
                        cur_mean=_safe_float(row["cur_mean"]),
                        mean_shift=float(row["mean_shift"]),
                        standardized_mean_shift=float(row["standardized_mean_shift"]),
                        ref_missing_rate=float(row["ref_missing_rate"]),
                        cur_missing_rate=float(row["cur_missing_rate"]),
                        missing_rate_shift=float(row["missing_rate_shift"]),
                    )
                )

        score_summary: ScoreDriftSummary | None = None
        if request.reference_scores is not None and request.current_scores is not None:
            raw_score = compute_score_drift(
                request.reference_scores,
                request.current_scores,
                reference_labels=request.reference_labels,
                current_labels=request.current_labels,
                n_bins=request.n_bins,
                ks_alpha=request.ks_alpha,
            )
            statuses.append(str(raw_score["psi_status"]))
            any_ks = any_ks or bool(raw_score["ks_drift_flag"])
            score_summary = ScoreDriftSummary(**raw_score)

        return DriftCheckResponse(
            overall_status=_resolve_worst_status(statuses),
            any_ks_drift=any_ks,
            feature_drift=feature_items,
            score_drift=score_summary,
        )

    return app


app: FastAPI = create_app()
