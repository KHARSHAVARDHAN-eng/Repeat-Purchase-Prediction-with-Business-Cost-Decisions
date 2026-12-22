"""Pydantic request and response schemas for the Repeat-Purchase Decision FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CostMatrixConfig(BaseModel):
    """Business-cost parameters used to evaluate expected net value and targeting decisions."""

    contact_cost: float = Field(default=5.0, ge=0.0, description="Fixed cost per targeted customer.")
    discount_cost: float = Field(
        default=15.0, ge=0.0, description="Promotional discount redeemed by targeted buyers."
    )
    lift_multiplier: float = Field(
        default=0.25,
        gt=0.0,
        description="Incremental conversion margin attribution factor (> 0).",
    )


class CustomerFeatureRow(BaseModel):
    """Leakage-safe customer feature snapshot matching Phase 1-3 canonical FEATURE_COLUMNS."""

    customer_id: str = Field(..., min_length=1)
    recency_days: float = Field(..., ge=0.0)
    tenure_days: float = Field(..., ge=0.0)
    frequency: int = Field(..., ge=1)
    monetary: float = Field(..., gt=0.0)
    aov: float = Field(..., gt=0.0)
    revenue_std: float = Field(default=0.0, ge=0.0)
    avg_margin_rate: float = Field(default=0.35, ge=0.0, le=1.0)
    total_margin: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional lifetime margin; computed as monetary * avg_margin_rate when omitted.",
    )
    orders_last_30d: int = Field(default=0, ge=0)
    orders_last_90d: int = Field(default=0, ge=0)
    revenue_last_90d: float = Field(default=0.0, ge=0.0)
    interpurchase_mean_days: float | None = Field(default=None, ge=0.0)
    interpurchase_std_days: float | None = Field(default=None, ge=0.0)
    interpurchase_min_days: float | None = Field(default=None, ge=0.0)
    interpurchase_max_days: float | None = Field(default=None, ge=0.0)
    last_interpurchase_days: float | None = Field(default=None, ge=0.0)
    recency_to_interpurchase_ratio: float | None = Field(default=None, ge=0.0)

    def to_feature_dict(self) -> dict[str, float | int | None]:
        total_margin = (
            self.total_margin
            if self.total_margin is not None
            else float(self.monetary * self.avg_margin_rate)
        )
        return {
            "recency_days": self.recency_days,
            "tenure_days": self.tenure_days,
            "frequency": self.frequency,
            "monetary": self.monetary,
            "aov": self.aov,
            "revenue_std": self.revenue_std,
            "avg_margin_rate": self.avg_margin_rate,
            "total_margin": total_margin,
            "orders_last_30d": self.orders_last_30d,
            "orders_last_90d": self.orders_last_90d,
            "revenue_last_90d": self.revenue_last_90d,
            "interpurchase_mean_days": self.interpurchase_mean_days,
            "interpurchase_std_days": self.interpurchase_std_days,
            "interpurchase_min_days": self.interpurchase_min_days,
            "interpurchase_max_days": self.interpurchase_max_days,
            "last_interpurchase_days": self.last_interpurchase_days,
            "recency_to_interpurchase_ratio": self.recency_to_interpurchase_ratio,
        }


class ScoreRequest(BaseModel):
    """Batch customer scoring request with optional cost-matrix and threshold overrides."""

    customers: list[CustomerFeatureRow] = Field(..., min_length=1, max_length=5000)
    cost_matrix: CostMatrixConfig | None = None
    threshold_override: float | None = Field(default=None, ge=0.0, le=1.01)
    top_k_reasons: int = Field(default=5, ge=1, le=17)
    include_shap: bool = True


class ShapReason(BaseModel):
    """Single top-k SHAP reason code for a customer prediction."""

    feature: str
    value: float | None
    shap_impact: float
    abs_shap_impact: float
    direction: Literal["increases_repeat_prob", "decreases_repeat_prob", "neutral"]


class CustomerScoreResult(BaseModel):
    """Per-customer repeat-purchase prediction, business-cost decision, and SHAP reasons."""

    customer_id: str
    repeat_probability: float
    expected_margin: float
    expected_net_value: float
    breakeven_probability: float | None
    threshold_used: float
    target_flag: bool
    reasons: list[ShapReason]


class ScoreResponse(BaseModel):
    """Batch scoring response summarizing decisions, expected value, and per-customer outputs."""

    model_family: str
    calibration_method: str
    horizon_days: int
    threshold_used: float
    threshold_source: Literal[
        "request_override",
        "phase3_val_optimal",
        "cost_matrix_breakeven",
        "default",
    ]
    cost_matrix: CostMatrixConfig
    total_customers: int
    targeted_count: int
    total_expected_net_value: float
    results: list[CustomerScoreResult]


class HealthResponse(BaseModel):
    """Service readiness, loaded artifact manifest metadata, and horizon configuration."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    artifact_dir: str
    manifest_exists: bool
    horizon_days: int
    default_threshold: float | None
    champion: dict[str, Any] | None
    detail: str | None = None


class DriftCheckRequest(BaseModel):
    """Feature and/or score drift monitoring payload comparing reference vs. current batches."""

    reference_features: dict[str, list[float | None]] | None = None
    current_features: dict[str, list[float | None]] | None = None
    reference_scores: list[float] | None = None
    current_scores: list[float] | None = None
    reference_labels: list[int] | None = None
    current_labels: list[int] | None = None
    n_bins: int = Field(default=10, ge=2, le=50)
    ks_alpha: float = Field(default=0.01, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_pairs(self) -> DriftCheckRequest:
        has_feat_pair = self.reference_features is not None or self.current_features is not None
        has_score_pair = self.reference_scores is not None or self.current_scores is not None

        if not has_feat_pair and not has_score_pair:
            raise ValueError(
                "Provide at least one pair: (reference_features, current_features) "
                "or (reference_scores, current_scores)."
            )

        if (self.reference_features is None) != (self.current_features is None):
            raise ValueError("reference_features and current_features must be provided together.")
        if (self.reference_scores is None) != (self.current_scores is None):
            raise ValueError("reference_scores and current_scores must be provided together.")
        if (self.reference_labels is None) != (self.current_labels is None):
            raise ValueError("reference_labels and current_labels must be provided together.")

        if self.reference_features is not None and self.current_features is not None:
            ref_keys = set(self.reference_features.keys())
            cur_keys = set(self.current_features.keys())
            common = ref_keys & cur_keys
            if not common:
                raise ValueError(
                    "reference_features and current_features share no common feature keys."
                )
            for key in common:
                if len(self.reference_features[key]) == 0 or len(self.current_features[key]) == 0:
                    raise ValueError(f"Feature {key!r} arrays must be non-empty.")

        if self.reference_scores is not None and self.current_scores is not None:
            if len(self.reference_scores) == 0 or len(self.current_scores) == 0:
                raise ValueError("reference_scores and current_scores must be non-empty.")
            if self.reference_labels is not None and self.current_labels is not None:
                if len(self.reference_labels) != len(self.reference_scores):
                    raise ValueError("reference_labels length must match reference_scores length.")
                if len(self.current_labels) != len(self.current_scores):
                    raise ValueError("current_labels length must match current_scores length.")
        elif self.reference_labels is not None:
            raise ValueError("reference_labels/current_labels require reference_scores/current_scores.")

        return self


class FeatureDriftItem(BaseModel):
    """Per-feature PSI, KS test, mean shift, and missing-rate shift summary."""

    feature: str
    psi: float
    psi_status: Literal["stable", "moderate_drift", "significant_drift"]
    ks_stat: float
    ks_pvalue: float
    ks_drift_flag: bool
    ref_mean: float | None
    cur_mean: float | None
    mean_shift: float
    standardized_mean_shift: float
    ref_missing_rate: float
    cur_missing_rate: float
    missing_rate_shift: float


class ScoreDriftSummary(BaseModel):
    """Prediction-score PSI/KS drift and optional realized base-rate shift metrics."""

    psi: float
    psi_status: Literal["stable", "moderate_drift", "significant_drift"]
    ks_stat: float
    ks_pvalue: float
    ks_drift_flag: bool
    ref_mean_score: float
    cur_mean_score: float
    mean_score_shift: float
    ref_p90_score: float
    cur_p90_score: float
    ref_positive_rate: float | None = None
    cur_positive_rate: float | None = None
    positive_rate_shift: float | None = None
    ref_calibration_gap: float | None = None
    cur_calibration_gap: float | None = None


class DriftCheckResponse(BaseModel):
    """Aggregated drift report returned by POST /drift-check."""

    overall_status: Literal["stable", "moderate_drift", "significant_drift"]
    any_ks_drift: bool
    feature_drift: list[FeatureDriftItem]
    score_drift: ScoreDriftSummary | None
