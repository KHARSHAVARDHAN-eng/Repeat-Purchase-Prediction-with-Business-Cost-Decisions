"""Compact Streamlit demo for repeat-purchase scoring, business-cost sliders, SHAP, and drift."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.api.app import DEFAULT_PHASE3_DIR, ModelArtifactLoader
from src.decision.cost_engine import CostMatrix
from src.decision.explain import compute_shap_explanations, get_customer_reason_codes
from src.monitoring.drift import compute_feature_drift

DEFAULT_API_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

SAMPLE_CUSTOMERS: list[dict[str, Any]] = [
    {
        "customer_id": "CUST_HIGH_LOYAL",
        "recency_days": 5.0,
        "tenure_days": 380.0,
        "frequency": 28,
        "monetary": 12400.0,
        "aov": 442.86,
        "revenue_std": 120.0,
        "avg_margin_rate": 0.35,
        "orders_last_30d": 3,
        "orders_last_90d": 8,
        "revenue_last_90d": 3650.0,
        "interpurchase_mean_days": 13.5,
        "interpurchase_std_days": 4.2,
        "interpurchase_min_days": 4.0,
        "interpurchase_max_days": 24.0,
        "last_interpurchase_days": 11.0,
        "recency_to_interpurchase_ratio": 0.37,
    },
    {
        "customer_id": "CUST_BORDERLINE",
        "recency_days": 74.0,
        "tenure_days": 220.0,
        "frequency": 3,
        "monetary": 780.0,
        "aov": 260.0,
        "revenue_std": 45.0,
        "avg_margin_rate": 0.35,
        "orders_last_30d": 0,
        "orders_last_90d": 1,
        "revenue_last_90d": 240.0,
        "interpurchase_mean_days": 73.0,
        "interpurchase_std_days": 18.0,
        "interpurchase_min_days": 55.0,
        "interpurchase_max_days": 91.0,
        "last_interpurchase_days": 91.0,
        "recency_to_interpurchase_ratio": 1.01,
    },
    {
        "customer_id": "CUST_DORMANT",
        "recency_days": 410.0,
        "tenure_days": 410.0,
        "frequency": 1,
        "monetary": 95.0,
        "aov": 95.0,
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


def _api_request(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _score_locally(
    customers: list[dict[str, Any]],
    contact_cost: float,
    discount_cost: float,
    lift_multiplier: float,
    threshold_override: float | None,
    top_k: int,
) -> dict[str, Any]:
    bundle = ModelArtifactLoader().load()
    df = pd.DataFrame(customers)
    if "total_margin" not in df.columns:
        df["total_margin"] = df["monetary"] * df["avg_margin_rate"]
    X = df.loc[:, list(bundle.feature_columns)]
    probs = np.clip(bundle.model.predict_proba(X)[:, 1], 0.0, 1.0)

    cm = CostMatrix(
        contact_cost=contact_cost,
        discount_cost=discount_cost,
        lift_multiplier=lift_multiplier,
    )
    margins = cm.compute_expected_margin(X)
    ev = cm.expected_profit_per_customer(probs, margins)
    be = cm.breakeven_probability(margins)

    if threshold_override is not None:
        thresholds = np.full(len(X), threshold_override)
        flags = probs >= thresholds
    else:
        thresholds = np.where(np.isfinite(be), np.minimum(be, 1.01), 1.01)
        flags = ev > 0.0

    shap_res = compute_shap_explanations(bundle.base_model, X, feature_columns=bundle.feature_columns)
    explanations = get_customer_reason_codes(
        shap_res,
        customer_ids=df["customer_id"].astype(str).tolist(),
        predicted_probs=probs,
        top_k=top_k,
    )

    results = [
        {
            "customer_id": str(df["customer_id"].iloc[i]),
            "repeat_probability": float(probs[i]),
            "expected_margin": float(margins[i]),
            "expected_net_value": float(ev[i]),
            "threshold_used": float(thresholds[i]),
            "target_flag": bool(flags[i]),
            "reasons": explanations[i]["reasons"],
        }
        for i in range(len(X))
    ]
    return {
        "model_family": bundle.model_family,
        "calibration_method": bundle.calibration_method,
        "horizon_days": bundle.horizon_days,
        "targeted_count": int(np.sum(flags)),
        "total_expected_net_value": float(np.sum(ev[flags])) if np.any(flags) else 0.0,
        "results": results,
    }


def _load_phase3_summary() -> dict[str, Any] | None:
    path = DEFAULT_PHASE3_DIR / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="Repeat-Purchase Decisions", layout="wide")
    st.title("Repeat-Purchase Prediction & Business-Cost Decisions")

    with st.sidebar:
        st.header("Configuration")
        mode = st.radio("Inference Mode", ["Local Artifacts", "FastAPI Backend"])
        api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL) if mode == "FastAPI Backend" else ""
        st.divider()
        contact_cost = st.slider("Contact Cost ($)", 0.0, 25.0, 5.0, 0.5)
        discount_cost = st.slider("Discount Cost ($)", 0.0, 50.0, 15.0, 1.0)
        lift_multiplier = st.slider("Lift Multiplier", 0.05, 1.00, 0.25, 0.05)
        use_thr = st.checkbox("Override Probability Threshold", value=False)
        threshold_override = st.slider("Threshold", 0.0, 1.0, 0.20, 0.01) if use_thr else None
        top_k = st.slider("Top-K SHAP Reasons", 3, 10, 5, 1)

    # Phase 3 summary KPI cards (profit & Q4 drift snapshot)
    p3 = _load_phase3_summary()
    if p3:
        champ_label = p3["champion"]["label"]
        champ_row = next(
            (r for r in p3["profit_comparison"] if r["policy"] == champ_label),
            None,
        )
        drift_info = p3.get("score_and_target_drift_val_to_test", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Champion", f"{p3['champion']['model_family']} ({p3['champion']['calibration_method']})")
        if champ_row:
            c2.metric("Phase 3 Test Profit", f"${champ_row['test_net_profit']:,.2f}", f"ROI {champ_row['test_roi']:.1%}")
            c3.metric("Lift vs. Target-All", f"${champ_row['test_profit_lift_vs_target_all']:,.2f}")
        if "positive_rate_shift" in drift_info:
            c4.metric(
                "Test Pos-Rate Shift",
                f"{drift_info['cur_positive_rate']:.1%}",
                f"{drift_info['positive_rate_shift']:+.1%} (PSI {drift_info['psi']:.3f})",
            )

    # Customer scoring input (CSV upload or sample records)
    st.subheader("Customer Scoring & Expected-Profit Decisions")
    uploaded = st.file_uploader("Upload customer features CSV (optional)", type=["csv"])
    if uploaded is not None:
        input_df = pd.read_csv(uploaded)
        customers = json.loads(input_df.to_json(orient="records"))
    else:
        customers = SAMPLE_CUSTOMERS

    try:
        if mode == "FastAPI Backend":
            payload: dict[str, Any] = {
                "customers": customers,
                "cost_matrix": {
                    "contact_cost": contact_cost,
                    "discount_cost": discount_cost,
                    "lift_multiplier": lift_multiplier,
                },
                "top_k_reasons": top_k,
                "include_shap": True,
            }
            if threshold_override is not None:
                payload["threshold_override"] = threshold_override
            scored = _api_request(f"{api_url.rstrip('/')}/score", payload)
        else:
            scored = _score_locally(
                customers, contact_cost, discount_cost, lift_multiplier, threshold_override, top_k
            )
    except (FileNotFoundError, urllib.error.URLError, ValueError) as exc:
        st.error(f"Scoring failed: {exc}")
        return

    res_df = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k != "reasons"}
            for r in scored["results"]
        ]
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Scored Customers", len(res_df))
    m2.metric("Targeted", int(scored["targeted_count"]))
    m3.metric("Total Targeted Expected Value", f"${scored['total_expected_net_value']:,.2f}")
    st.dataframe(res_df, use_container_width=True)

    # Interactive SHAP reason codes
    st.subheader("Per-Customer SHAP Reason Codes")
    selected_id = st.selectbox("Select Customer", [r["customer_id"] for r in scored["results"]])
    selected = next(r for r in scored["results"] if r["customer_id"] == selected_id)
    reason_df = pd.DataFrame(selected["reasons"])
    st.dataframe(reason_df, use_container_width=True)

    # Compact drift check preview
    with st.expander("Quick Drift Check (Sample Batch vs. Shifted Batch)"):
        if st.button("Run Drift Check"):
            base_df = pd.DataFrame(customers)
            shifted_df = base_df.copy()
            shifted_df["recency_days"] = shifted_df["recency_days"] + 60.0
            drift_tbl = compute_feature_drift(
                base_df, shifted_df, feature_columns=["recency_days", "frequency", "monetary"]
            )
            st.dataframe(drift_tbl[["feature", "psi", "psi_status", "ks_stat", "mean_shift"]], use_container_width=True)


if __name__ == "__main__":
    main()
