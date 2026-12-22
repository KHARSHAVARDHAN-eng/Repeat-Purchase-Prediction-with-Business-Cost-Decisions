# Repeat-Purchase Prediction with Business-Cost Decisions

Predict customer repeat-purchase probabilities over a configurable horizon (`HORIZON_DAYS`) and translate calibrated probabilities into profit-maximizing actions under explicit business costs.

## Stack

- **Data & Storage:** Python, pandas, NumPy, SQLAlchemy, psycopg (PostgreSQL), openpyxl
- **Modeling & Tuning:** scikit-learn, LightGBM, XGBoost, Optuna, SHAP
- **Tracking & Serving:** MLflow, FastAPI, Uvicorn, Pydantic, Streamlit (optional UI), Docker
- **Testing:** pytest, httpx

## Repository Layout

```text
.
├── src/
│   ├── config.py        # Typed environment configuration
│   ├── data/            # Ingestion, leakage-safe cutoff features, chronological splits
│   ├── models/          # Baselines (RFM, LogisticRegression), Optuna GBDTs, calibration, MLflow
│   ├── decision/        # Cost matrix, threshold sweep, sensitivity analysis, SHAP reason codes
│   ├── monitoring/      # PSI/KS/mean-shift drift and segment-level profit/performance slicing
│   └── api/             # FastAPI scoring, business-cost decision, and drift endpoints
├── app/
│   └── streamlit_app.py # Compact interactive cost-slider, scoring, SHAP, and drift demo
├── scripts/             # CLI entrypoints for data fetch and Phases 1-3
├── tests/               # Automated unit and FastAPI TestClient test suites
├── Dockerfile           # Container image for FastAPI (and optional Streamlit UI)
├── docker-compose.yml   # Local compose stack (api + ui/infra profiles)
├── .env.example         # Environment variable template
└── pyproject.toml       # Project metadata and dependencies
```

## Quickstart

```bash
cp .env.example .env
uv sync --group dev
uv run pytest
uv run python scripts/run_phase1.py
uv run python scripts/fetch_real_data.py
uv run python scripts/run_phase2.py --input data/processed/online_retail_ii.parquet
uv run python scripts/run_phase3.py
```

## FastAPI Scoring & Drift Service

Start the API locally (loads `artifacts/phase2/` and optional Phase 3 threshold from `artifacts/phase3/summary.json`):

```bash
uv run uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### API `curl` Examples

Health check:

```bash
curl -s http://localhost:8000/health | jq .
```

Score customer rows with optional cost-matrix overrides and SHAP reason codes:

```bash
curl -s -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
        "customer_id": "CUST_13798",
        "recency_days": 6.0,
        "tenure_days": 365.0,
        "frequency": 24,
        "monetary": 9600.0,
        "aov": 400.0,
        "avg_margin_rate": 0.35,
        "orders_last_30d": 2,
        "orders_last_90d": 7,
        "revenue_last_90d": 2800.0,
        "interpurchase_mean_days": 15.0,
        "interpurchase_std_days": 4.0,
        "interpurchase_min_days": 5.0,
        "interpurchase_max_days": 30.0,
        "last_interpurchase_days": 12.0,
        "recency_to_interpurchase_ratio": 0.40
      }
    ],
    "cost_matrix": {"contact_cost": 5.0, "discount_cost": 15.0, "lift_multiplier": 0.25},
    "top_k_reasons": 5
  }' | jq .
```

Run a feature/score drift & base-rate shift check:

```bash
curl -s -X POST http://localhost:8000/drift-check \
  -H "Content-Type: application/json" \
  -d '{
    "reference_features": {"recency_days": [5, 12, 20, 35, 60, 90, 120, 150, 180, 210]},
    "current_features": {"recency_days": [45, 70, 95, 120, 150, 185, 220, 260, 300, 340]},
    "reference_scores": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60],
    "current_scores": [0.10, 0.16, 0.21, 0.24, 0.31, 0.35, 0.39, 0.46, 0.51, 0.59],
    "reference_labels": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
    "current_labels": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
  }' | jq .
```

## Optional Streamlit Demo & Docker Compose

Run the optional Streamlit demo locally:

```bash
uv sync --extra ui
uv run streamlit run app/streamlit_app.py
```

Run with Docker Compose:

```bash
# FastAPI service only (mounts ./artifacts read-only)
docker compose up --build api

# FastAPI + Streamlit UI (http://localhost:8501)
docker compose --profile ui up --build

# Include local PostgreSQL + MLflow tracking server (http://localhost:5000)
docker compose --profile ui --profile infra up --build
```

## Phase Checklist

- [x] **Phase 0:** Clean repository bootstrap, package layout, configuration, and smoke tests
- [x] **Phase 1:** Data ingestion (synthetic + CSV/Parquet), leakage-safe cutoff features, chronological splits, and RFM/LogisticRegression baselines
- [x] **Phase 2:** UCI Online Retail II fetcher, GBDT models (LightGBM, XGBoost), Optuna tuning, probability calibration (sigmoid/isotonic + ECE), local artifact manifest, and MLflow tracking
- [x] **Phase 3:** Business-cost decision engine, threshold sweep & sensitivity analysis, SHAP explainability, and PSI/KS drift + segment monitoring
- [x] **Phase 4:** FastAPI scoring & drift API (`/health`, `/score`, `/drift-check`), optional Streamlit demo, Dockerfile & Docker Compose profiles, and TestClient suite
