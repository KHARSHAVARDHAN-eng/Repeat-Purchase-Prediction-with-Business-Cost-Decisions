"""Phase 2 GBDT training (LightGBM & XGBoost), Optuna tuning, calibration, and MLflow logging."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.config import PROJECT_ROOT, load_settings
from src.data.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.splits import ChronologicalSplits
from src.models.baseline import (
    BaselineEvaluation,
    evaluate_binary_predictions,
    fit_and_evaluate_baselines,
)

SUPPORTED_GBDT_MODELS: tuple[str, ...] = ("lightgbm", "xgboost")
SUPPORTED_TUNE_METRICS: tuple[str, ...] = ("pr_auc", "log_loss", "brier_score")
SUPPORTED_CALIBRATION_METHODS: tuple[str, ...] = ("sigmoid", "isotonic")
DEFAULT_ARTIFACT_DIR: Path = PROJECT_ROOT / "artifacts" / "phase2"
DEFAULT_EXPERIMENT_NAME: str = "repeat-purchase-phase2"

_HIGHER_IS_BETTER: dict[str, bool] = {
    "pr_auc": True,
    "roc_auc": True,
    "lift_at_10pct": True,
    "lift_at_20pct": True,
    "brier_score": False,
    "log_loss": False,
    "ece": False,
}


def compute_expected_calibration_error(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width or equal-mass bins."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    if strategy not in {"uniform", "quantile"}:
        raise ValueError(f"Unsupported ECE strategy: {strategy!r}; expected 'uniform' or 'quantile'")

    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and y_prob must be non-empty arrays of equal length")
    if not np.isfinite(p).all():
        raise ValueError("y_prob must contain only finite values")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("y_prob values must lie within [0.0, 1.0]")

    if strategy == "uniform":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        bin_edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(bin_edges) < 2:
            return float(abs(np.mean(y) - np.mean(p)))

    interior = bin_edges[1:-1]
    bin_ids = np.digitize(p, interior, right=True)
    n_total = float(len(y))
    ece = 0.0

    for b in range(len(bin_edges) - 1):
        mask = bin_ids == b
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(y[mask]))
        bin_conf = float(np.mean(p[mask]))
        ece += (count / n_total) * abs(bin_acc - bin_conf)

    return float(np.clip(ece, 0.0, 1.0))


def evaluate_calibrated_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    ece_bins: int = 10,
) -> dict[str, float]:
    """Evaluate binary probabilities with ranking, lift, proper scoring rules, and ECE."""
    metrics = evaluate_binary_predictions(y_true, y_prob)
    metrics["ece"] = compute_expected_calibration_error(y_true, y_prob, n_bins=ece_bins)
    return metrics


def _build_gbdt_estimator(
    model_family: str,
    params: dict[str, Any],
    *,
    seed: int,
) -> BaseEstimator:
    """Instantiate a deterministic LightGBM or XGBoost binary classifier."""
    if model_family == "lightgbm":
        return LGBMClassifier(
            objective="binary",
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            subsample_freq=1,
            verbosity=-1,
            **params,
        )
    if model_family == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            **params,
        )
    raise ValueError(
        f"Unsupported model_family={model_family!r}; expected one of {SUPPORTED_GBDT_MODELS}"
    )


def _suggest_gbdt_params(trial: optuna.Trial, model_family: str) -> dict[str, Any]:
    """Suggest bounded hyperparameter search space for LightGBM or XGBoost."""
    if model_family == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 360),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
    if model_family == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 360),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 2.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        }
    raise ValueError(
        f"Unsupported model_family={model_family!r}; expected one of {SUPPORTED_GBDT_MODELS}"
    )


def tune_gbdt_model(
    model_family: str,
    splits: ChronologicalSplits,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    n_trials: int = 15,
    tune_metric: str = "pr_auc",
    seed: int = 42,
) -> tuple[dict[str, Any], float, BaseEstimator]:
    """Tune LightGBM or XGBoost with Optuna strictly on train->val splits and refit best model."""
    if model_family not in SUPPORTED_GBDT_MODELS:
        raise ValueError(
            f"Unsupported model_family={model_family!r}; expected one of {SUPPORTED_GBDT_MODELS}"
        )
    if tune_metric not in SUPPORTED_TUNE_METRICS:
        raise ValueError(
            f"Unsupported tune_metric={tune_metric!r}; expected one of {SUPPORTED_TUNE_METRICS}"
        )
    if n_trials <= 0:
        raise ValueError("n_trials must be a positive integer")

    cols = list(feature_columns)
    X_train = splits.train.loc[:, cols]
    y_train = splits.train[TARGET_COLUMN].to_numpy(dtype=int)
    X_val = splits.val.loc[:, cols]
    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=int)

    direction = "maximize" if _HIGHER_IS_BETTER[tune_metric] else "minimize"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction=direction, sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_gbdt_params(trial, model_family)
        estimator = _build_gbdt_estimator(model_family, params, seed=seed)
        estimator.fit(X_train, y_train)
        val_prob = estimator.predict_proba(X_val)[:, 1]
        metrics = evaluate_calibrated_predictions(y_val, val_prob)
        return float(metrics[tune_metric])

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_estimator = _build_gbdt_estimator(model_family, best_params, seed=seed)
    best_estimator.fit(X_train, y_train)
    return best_params, float(study.best_value), best_estimator


def _build_train_calibration_cv(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    *,
    n_splits: int = 3,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build out-of-fold CV splits strictly within `train_df` (grouped by cutoff when possible)."""
    if "as_of_date" in train_df.columns:
        unique_cutoffs = sorted(train_df["as_of_date"].unique())
        if len(unique_cutoffs) >= n_splits:
            cutoff_blocks = np.array_split(unique_cutoffs, n_splits)
            folds: list[tuple[np.ndarray, np.ndarray]] = []
            as_of_series = train_df["as_of_date"].to_numpy()
            all_idx = np.arange(len(train_df))
            valid_blocks = True
            for block in cutoff_blocks:
                val_mask = np.isin(as_of_series, block)
                tr_idx = all_idx[~val_mask]
                va_idx = all_idx[val_mask]
                if (
                    len(tr_idx) == 0
                    or len(va_idx) == 0
                    or len(np.unique(y_train[tr_idx])) < 2
                    or len(np.unique(y_train[va_idx])) < 2
                ):
                    valid_blocks = False
                    break
                folds.append((tr_idx, va_idx))
            if valid_blocks and len(folds) >= 2:
                return folds

    min_class_count = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))
    effective_splits = max(2, min(n_splits, min_class_count))
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_train)), y_train))


@dataclass(frozen=True)
class CalibratedVariantEvaluation:
    """Evaluation summary for a single calibration variant (uncalibrated, sigmoid, or isotonic)."""

    calibration_method: str
    estimator: BaseEstimator
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    val_probabilities: np.ndarray
    test_probabilities: np.ndarray


@dataclass(frozen=True)
class GBDTFamilyResult:
    """Tuning, calibration comparison, and selected variant for a single GBDT model family."""

    model_family: str
    best_params: dict[str, Any]
    best_tune_score: float
    base_estimator: BaseEstimator
    variants: dict[str, CalibratedVariantEvaluation]
    best_calibration_method: str

    @property
    def selected_variant(self) -> CalibratedVariantEvaluation:
        return self.variants[self.best_calibration_method]


@dataclass(frozen=True)
class Phase2Results:
    """Full Phase 2 run output: baselines, tuned/calibrated GBDTs, champion model, and tracking metadata."""

    baselines: dict[str, dict[str, dict[str, float]]]
    models: dict[str, GBDTFamilyResult]
    best_model_family: str
    best_calibration_method: str
    tune_metric: str
    artifact_dir: Path
    manifest_path: Path
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    mlflow_parent_run_id: str | None
    mlflow_child_run_ids: dict[str, str]

    @property
    def champion(self) -> CalibratedVariantEvaluation:
        return self.models[self.best_model_family].variants[self.best_calibration_method]

    @property
    def champion_base_estimator(self) -> BaseEstimator:
        return self.models[self.best_model_family].base_estimator


def calibrate_and_evaluate_family(
    model_family: str,
    base_estimator: BaseEstimator,
    best_params: dict[str, Any],
    best_tune_score: float,
    splits: ChronologicalSplits,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    calibration_methods: Sequence[str] = SUPPORTED_CALIBRATION_METHODS,
    cv_splits: int = 3,
    seed: int = 42,
) -> GBDTFamilyResult:
    """Compare uncalibrated vs. out-of-fold calibrated variants strictly on held-out val/test."""
    for method in calibration_methods:
        if method not in SUPPORTED_CALIBRATION_METHODS:
            raise ValueError(
                f"Unsupported calibration method {method!r}; expected subset of {SUPPORTED_CALIBRATION_METHODS}"
            )

    cols = list(feature_columns)
    X_train = splits.train.loc[:, cols]
    y_train = splits.train[TARGET_COLUMN].to_numpy(dtype=int)
    X_val = splits.val.loc[:, cols]
    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=int)
    X_test = splits.test.loc[:, cols]
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)

    variants: dict[str, CalibratedVariantEvaluation] = {}

    uncal_val_p = base_estimator.predict_proba(X_val)[:, 1]
    uncal_test_p = base_estimator.predict_proba(X_test)[:, 1]
    variants["uncalibrated"] = CalibratedVariantEvaluation(
        calibration_method="uncalibrated",
        estimator=base_estimator,
        val_metrics=evaluate_calibrated_predictions(y_val, uncal_val_p),
        test_metrics=evaluate_calibrated_predictions(y_test, uncal_test_p),
        val_probabilities=uncal_val_p,
        test_probabilities=uncal_test_p,
    )

    oof_folds = _build_train_calibration_cv(splits.train, y_train, n_splits=cv_splits, seed=seed)

    for method in calibration_methods:
        calibrator = CalibratedClassifierCV(
            estimator=clone(base_estimator),
            method=method,
            cv=oof_folds,
        )
        calibrator.fit(X_train, y_train)
        cal_val_p = calibrator.predict_proba(X_val)[:, 1]
        cal_test_p = calibrator.predict_proba(X_test)[:, 1]
        variants[method] = CalibratedVariantEvaluation(
            calibration_method=method,
            estimator=calibrator,
            val_metrics=evaluate_calibrated_predictions(y_val, cal_val_p),
            test_metrics=evaluate_calibrated_predictions(y_test, cal_test_p),
            val_probabilities=cal_val_p,
            test_probabilities=cal_test_p,
        )

    # Select best calibration variant per family using validation Brier score (never test!)
    best_cal_method = min(
        variants.keys(),
        key=lambda m: (
            variants[m].val_metrics["brier_score"],
            variants[m].val_metrics["log_loss"],
            -variants[m].val_metrics["pr_auc"],
        ),
    )

    return GBDTFamilyResult(
        model_family=model_family,
        best_params=best_params,
        best_tune_score=best_tune_score,
        base_estimator=base_estimator,
        variants=variants,
        best_calibration_method=best_cal_method,
    )


def resolve_mlflow_tracking_uri(explicit_uri: str | None = None) -> str:
    """Resolve MLflow tracking URI from argument, Settings, or local SQLite fallback."""
    fallback_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').resolve()}"

    if explicit_uri is not None and explicit_uri.strip():
        uri = explicit_uri.strip()
    else:
        raw_env = os.environ.get("MLFLOW_TRACKING_URI")
        if raw_env is not None and not raw_env.strip():
            return fallback_uri
        try:
            uri = load_settings().mlflow_tracking_uri.strip()
        except Exception:
            return fallback_uri

    if not uri:
        return fallback_uri

    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        rel_part = uri[len("sqlite:///") :]
        if rel_part and not Path(rel_part).is_absolute():
            return f"sqlite:///{(PROJECT_ROOT / rel_part).resolve()}"
    return uri


def _derive_local_artifact_location(tracking_uri: str) -> str | None:
    """Derive a co-located local artifact URI when tracking uses a local sqlite:/// database."""
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    db_part = tracking_uri[len(prefix) :]
    db_path = Path(db_part)
    if not db_path.is_absolute():
        db_path = (PROJECT_ROOT / db_path).resolve()
    return (db_path.parent / "mlartifacts").resolve().as_uri()


def _configure_mlflow_experiment(tracking_uri: str, experiment_name: str) -> None:
    """Point MLflow at `tracking_uri` and ensure `experiment_name` exists cleanly."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        artifact_location = _derive_local_artifact_location(tracking_uri)
        if artifact_location is not None:
            mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
        else:
            mlflow.create_experiment(experiment_name)
    mlflow.set_experiment(experiment_name)


def _baseline_metrics_with_ece(
    splits: ChronologicalSplits,
    baseline_results: dict[str, BaselineEvaluation],
) -> dict[str, dict[str, dict[str, float]]]:
    """Attach ECE to Phase 1 baseline evaluations for apples-to-apples Phase 2 comparison."""
    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for name, evaluation in baseline_results.items():
        summary[name] = {
            "val": evaluate_calibrated_predictions(y_val, evaluation.val_probabilities),
            "test": evaluate_calibrated_predictions(y_test, evaluation.test_probabilities),
        }
    return summary


def _select_champion_family(
    models: dict[str, GBDTFamilyResult],
    tune_metric: str,
) -> str:
    """Select the overall winning GBDT family strictly using validation performance."""
    higher_is_better = _HIGHER_IS_BETTER[tune_metric]

    def sort_key(family: str) -> tuple[float, float, float]:
        val_metrics = models[family].selected_variant.val_metrics
        primary = -val_metrics[tune_metric] if higher_is_better else val_metrics[tune_metric]
        return (primary, val_metrics["brier_score"], val_metrics["log_loss"])

    return min(models.keys(), key=sort_key)


def _build_split_summary(splits: ChronologicalSplits) -> dict[str, Any]:
    return {
        "horizon_days": splits.cutoffs.horizon_days,
        "train": {
            "rows": int(len(splits.train)),
            "customers": int(splits.train["customer_id"].nunique()),
            "base_rate": float(splits.train[TARGET_COLUMN].mean()),
            "cutoffs": [ts.isoformat() for ts in splits.cutoffs.train],
        },
        "val": {
            "rows": int(len(splits.val)),
            "customers": int(splits.val["customer_id"].nunique()),
            "base_rate": float(splits.val[TARGET_COLUMN].mean()),
            "cutoffs": [ts.isoformat() for ts in splits.cutoffs.val],
        },
        "test": {
            "rows": int(len(splits.test)),
            "customers": int(splits.test["customer_id"].nunique()),
            "base_rate": float(splits.test[TARGET_COLUMN].mean()),
            "cutoffs": [ts.isoformat() for ts in splits.cutoffs.test],
        },
    }


def run_phase2_training(
    splits: ChronologicalSplits,
    *,
    model_families: Sequence[str] = SUPPORTED_GBDT_MODELS,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    n_trials: int = 15,
    tune_metric: str = "pr_auc",
    calibration_methods: Sequence[str] = SUPPORTED_CALIBRATION_METHODS,
    cv_splits: int = 3,
    seed: int = 42,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    mlflow_tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    enable_mlflow: bool = True,
) -> Phase2Results:
    """Execute full Phase 2 flow: baselines, GBDT Optuna tuning, calibration, artifacts, and MLflow."""
    if not model_families:
        raise ValueError("model_families must contain at least one supported GBDT family")

    cols = list(feature_columns)
    out_dir = Path(artifact_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1 baselines for comparison
    raw_baselines = fit_and_evaluate_baselines(splits, feature_columns=cols, random_state=seed)
    baselines_summary = _baseline_metrics_with_ece(splits, raw_baselines)

    # Tune and calibrate each requested GBDT family
    family_results: dict[str, GBDTFamilyResult] = {}
    for idx, family in enumerate(model_families):
        family_seed = seed + idx
        best_params, best_tune_score, base_estimator = tune_gbdt_model(
            family,
            splits,
            feature_columns=cols,
            n_trials=n_trials,
            tune_metric=tune_metric,
            seed=family_seed,
        )
        family_results[family] = calibrate_and_evaluate_family(
            family,
            base_estimator,
            best_params,
            best_tune_score,
            splits,
            feature_columns=cols,
            calibration_methods=calibration_methods,
            cv_splits=cv_splits,
            seed=family_seed,
        )

    best_family = _select_champion_family(family_results, tune_metric=tune_metric)
    best_family_res = family_results[best_family]
    best_cal_method = best_family_res.best_calibration_method
    champion_variant = best_family_res.selected_variant

    # Persist local model artifacts under artifacts/phase2/
    saved_family_paths: dict[str, str] = {}
    for family, res in family_results.items():
        family_model_path = out_dir / f"{family}_{res.best_calibration_method}.joblib"
        joblib.dump(res.selected_variant.estimator, family_model_path)
        saved_family_paths[family] = str(family_model_path)

    best_model_path = out_dir / "best_model.joblib"
    best_base_model_path = out_dir / "best_base_model.joblib"
    joblib.dump(champion_variant.estimator, best_model_path)
    joblib.dump(best_family_res.base_estimator, best_base_model_path)

    resolved_uri = resolve_mlflow_tracking_uri(mlflow_tracking_uri)
    parent_run_id: str | None = None
    child_run_ids: dict[str, str] = {}
    manifest_path = out_dir / "manifest.json"

    def _build_manifest_payload(
        run_id: str | None,
        children: dict[str, str],
    ) -> dict[str, Any]:
        return {
            "phase": 2,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": {
                "seed": seed,
                "horizon_days": splits.cutoffs.horizon_days,
                "n_trials": n_trials,
                "tune_metric": tune_metric,
                "calibration_methods": list(calibration_methods),
                "cv_splits": cv_splits,
                "model_families": list(model_families),
            },
            "feature_columns": cols,
            "split_summary": _build_split_summary(splits),
            "selection_policy": {
                "within_family": "min val brier_score (tie-break: val log_loss, max val pr_auc)",
                "across_families": f"best val {tune_metric} on selected calibration variant",
            },
            "best_model": {
                "model_family": best_family,
                "calibration_method": best_cal_method,
                "best_params": best_family_res.best_params,
                "val_metrics": champion_variant.val_metrics,
                "test_metrics": champion_variant.test_metrics,
                "model_path": str(best_model_path),
                "base_model_path": str(best_base_model_path),
            },
            "models": {
                family: {
                    "best_params": res.best_params,
                    "best_tune_score": res.best_tune_score,
                    "best_calibration_method": res.best_calibration_method,
                    "saved_model_path": saved_family_paths[family],
                    "variants": {
                        variant_name: {
                            "val": variant.val_metrics,
                            "test": variant.test_metrics,
                        }
                        for variant_name, variant in res.variants.items()
                    },
                }
                for family, res in family_results.items()
            },
            "baselines": baselines_summary,
            "mlflow": {
                "enabled": enable_mlflow,
                "tracking_uri": resolved_uri,
                "experiment_name": experiment_name,
                "parent_run_id": run_id,
                "child_run_ids": children,
            },
        }

    # Write manifest prior to MLflow artifact upload; rewrite with run IDs right after
    manifest_payload = _build_manifest_payload(None, {})
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    if enable_mlflow:
        _configure_mlflow_experiment(resolved_uri, experiment_name)
        sample_X = splits.val.loc[:, cols].head(25).astype(float)
        pip_reqs = ["scikit-learn", "lightgbm", "xgboost", "pandas", "numpy"]

        with mlflow.start_run(run_name=f"phase2_seed_{seed}") as parent_run:
            parent_run_id = parent_run.info.run_id
            mlflow.log_params(
                {
                    "seed": seed,
                    "horizon_days": splits.cutoffs.horizon_days,
                    "n_trials": n_trials,
                    "tune_metric": tune_metric,
                    "calibration_methods": ",".join(calibration_methods),
                    "best_model_family": best_family,
                    "best_calibration_method": best_cal_method,
                }
            )
            mlflow.set_tags(
                {
                    "phase": "2",
                    "best_model_family": best_family,
                    "best_calibration_method": best_cal_method,
                }
            )

            # Log baseline comparison metrics on parent run for quick dashboard visibility
            for base_name, split_dict in baselines_summary.items():
                for split_key, metric_map in split_dict.items():
                    mlflow.log_metrics(
                        {f"baseline_{base_name}_{split_key}_{k}": v for k, v in metric_map.items()}
                    )

            # Log each GBDT family in a nested child run
            for family, res in family_results.items():
                with mlflow.start_run(run_name=f"{family}_tuned", nested=True) as child_run:
                    child_run_ids[family] = child_run.info.run_id
                    mlflow.log_params(
                        {
                            "model_family": family,
                            "best_calibration_method": res.best_calibration_method,
                            **res.best_params,
                        }
                    )
                    for variant_name, variant in res.variants.items():
                        mlflow.log_metrics(
                            {
                                f"val_{variant_name}_{k}": v
                                for k, v in variant.val_metrics.items()
                            }
                        )
                        mlflow.log_metrics(
                            {
                                f"test_{variant_name}_{k}": v
                                for k, v in variant.test_metrics.items()
                            }
                        )
                    family_sig = infer_signature(
                        sample_X,
                        res.selected_variant.estimator.predict_proba(sample_X),
                    )
                    mlflow.sklearn.log_model(
                        sk_model=res.selected_variant.estimator,
                        name=f"{family}_selected_model",
                        signature=family_sig,
                        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                        pip_requirements=pip_reqs,
                    )

            # Log champion metrics and model on parent run
            mlflow.log_metrics(
                {f"best_val_{k}": v for k, v in champion_variant.val_metrics.items()}
            )
            mlflow.log_metrics(
                {f"best_test_{k}": v for k, v in champion_variant.test_metrics.items()}
            )
            champ_sig = infer_signature(
                sample_X,
                champion_variant.estimator.predict_proba(sample_X),
            )
            mlflow.sklearn.log_model(
                sk_model=champion_variant.estimator,
                name="best_model",
                signature=champ_sig,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                pip_requirements=pip_reqs,
            )

            # Update manifest with populated MLflow run IDs and log it as a run artifact
            manifest_payload = _build_manifest_payload(parent_run_id, child_run_ids)
            manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(manifest_path), artifact_path="manifest")

    return Phase2Results(
        baselines=baselines_summary,
        models=family_results,
        best_model_family=best_family,
        best_calibration_method=best_cal_method,
        tune_metric=tune_metric,
        artifact_dir=out_dir,
        manifest_path=manifest_path,
        mlflow_tracking_uri=resolved_uri,
        mlflow_experiment_name=experiment_name,
        mlflow_parent_run_id=parent_run_id,
        mlflow_child_run_ids=child_run_ids,
    )
