# Repeat-Purchase Prediction with Business-Cost Decisions

Predict customer repeat-purchase probabilities over a configurable horizon (`HORIZON_DAYS`) and translate calibrated probabilities into profit-maximizing actions under explicit business costs.

## Stack

- **Data & Storage:** Python, pandas, NumPy, SQLAlchemy, psycopg (PostgreSQL)
- **Modeling & Tuning:** scikit-learn, LightGBM, XGBoost, Optuna, SHAP
- **Tracking & Serving:** MLflow, FastAPI, Uvicorn, Pydantic
- **Testing:** pytest

## Repository Layout

```text
.
├── src/
│   ├── config.py        # Typed environment configuration
│   ├── data/            # Ingestion, SQL storage, temporal features & labels
│   ├── models/          # Training, tuning, calibration, explainability
│   ├── decision/        # Cost matrix, expected-value policy, threshold optimization
│   ├── monitoring/      # Data/prediction drift and realized business value checks
│   └── api/             # FastAPI scoring & decision endpoints
├── scripts/             # CLI entrypoints for pipeline stages
├── tests/               # Automated test suite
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

## Phase Checklist

- [x] **Phase 0:** Clean repository bootstrap, package layout, configuration, and smoke tests
- [x] **Phase 1:** Data ingestion (synthetic + CSV/Parquet), leakage-safe cutoff features, chronological splits, and RFM/LogisticRegression baselines
- [x] **Phase 2:** UCI Online Retail II fetcher, GBDT models (LightGBM, XGBoost), Optuna tuning, probability calibration (sigmoid/isotonic + ECE), local artifact manifest, and MLflow tracking
- [x] **Phase 3:** Business-cost decision engine, threshold sweep & sensitivity analysis, SHAP explainability, and PSI/KS drift + segment monitoring
- [ ] **Phase 4:** Monitoring for feature/score drift, calibration health, and realized ROI
- [ ] **Phase 5:** FastAPI inference & decision API with end-to-end tests
