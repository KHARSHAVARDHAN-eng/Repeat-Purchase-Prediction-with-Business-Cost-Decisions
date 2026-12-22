"""Business-cost decision engine: CostMatrix, val-only threshold sweep, and profit comparison."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_THRESHOLD_GRID: np.ndarray = np.round(np.linspace(0.0, 1.0, 101), 4)


@dataclass(frozen=True)
class CostMatrix:
    """Configurable retention/marketing business-cost matrix.

    Economics for targeting customer `i` (`targeted_i = 1`):
    - Paid upfront regardless of conversion: `contact_cost`
    - Paid upon repeat purchase (`y_i = 1`): `discount_cost`
    - Incremental gross margin captured on repeat purchase (`y_i = 1`):
      `lift_multiplier * expected_margin_i`

    Therefore:
    - Realized profit for targeted TP (`y=1`): `lift_multiplier * M_i - contact_cost - discount_cost`
    - Realized profit for targeted FP (`y=0`): `-contact_cost`
    - Realized profit when not targeted (`targeted=0`): `0.0` (status-quo `target_none` baseline)
    - Expected net profit given calibrated `p_i`: `p_i * (lift_multiplier * M_i - discount_cost) - contact_cost`
    """

    contact_cost: float = 5.0
    discount_cost: float = 15.0
    lift_multiplier: float = 0.25
    expected_margin_fn: Callable[[pd.DataFrame], np.ndarray] | None = None
    name: str = "base"

    def __post_init__(self) -> None:
        if self.contact_cost < 0.0:
            raise ValueError("contact_cost must be non-negative")
        if self.discount_cost < 0.0:
            raise ValueError("discount_cost must be non-negative")
        if self.lift_multiplier <= 0.0:
            raise ValueError("lift_multiplier must be strictly positive")

    def compute_expected_margin(self, df: pd.DataFrame) -> np.ndarray:
        """Compute per-customer expected gross margin per repeat order from features or custom fn."""
        if self.expected_margin_fn is not None:
            margin = np.asarray(self.expected_margin_fn(df), dtype=float)
        elif {"aov", "avg_margin_rate"}.issubset(df.columns):
            margin = (df["aov"].to_numpy(dtype=float) * df["avg_margin_rate"].to_numpy(dtype=float))
        elif {"revenue", "margin_rate"}.issubset(df.columns):
            margin = (
                df["revenue"].to_numpy(dtype=float) * df["margin_rate"].to_numpy(dtype=float)
            )
        else:
            raise ValueError(
                "DataFrame must contain ('aov', 'avg_margin_rate') or ('revenue', 'margin_rate'), "
                "or CostMatrix.expected_margin_fn must be provided"
            )

        if len(margin) != len(df):
            raise ValueError("expected_margin length must match input DataFrame row count")
        if not np.isfinite(margin).all():
            raise ValueError("expected_margin must contain only finite values")
        if (margin < 0.0).any():
            raise ValueError("expected_margin values must be non-negative")
        return margin

    def expected_profit_per_customer(
        self,
        y_prob: np.ndarray | pd.Series,
        expected_margin: np.ndarray | pd.Series,
    ) -> np.ndarray:
        """Compute expected net incremental profit if each customer is targeted."""
        p = np.asarray(y_prob, dtype=float)
        m = np.asarray(expected_margin, dtype=float)
        if len(p) != len(m):
            raise ValueError("y_prob and expected_margin must have matching lengths")
        return p * (self.lift_multiplier * m - self.discount_cost) - self.contact_cost

    def realized_profit_per_customer(
        self,
        y_true: np.ndarray | pd.Series,
        targeted: np.ndarray | pd.Series,
        expected_margin: np.ndarray | pd.Series,
    ) -> np.ndarray:
        """Compute realized net incremental profit per customer under binary targeting decisions."""
        y = np.asarray(y_true, dtype=int)
        t = np.asarray(targeted, dtype=bool)
        m = np.asarray(expected_margin, dtype=float)
        if not (len(y) == len(t) == len(m)):
            raise ValueError("y_true, targeted, and expected_margin must have matching lengths")

        profits = np.zeros(len(y), dtype=float)
        tp_mask = t & (y == 1)
        fp_mask = t & (y == 0)
        profits[tp_mask] = (
            self.lift_multiplier * m[tp_mask] - self.contact_cost - self.discount_cost
        )
        profits[fp_mask] = -self.contact_cost
        return profits

    def breakeven_probability(self, expected_margin: np.ndarray | pd.Series) -> np.ndarray:
        """Return per-customer minimum probability needed for non-negative expected profit."""
        m = np.asarray(expected_margin, dtype=float)
        net_buyer_gain = self.lift_multiplier * m - self.discount_cost
        out = np.full(len(m), np.inf, dtype=float)
        positive_gain = net_buyer_gain > 0.0
        out[positive_gain] = self.contact_cost / net_buyer_gain[positive_gain]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "contact_cost": float(self.contact_cost),
            "discount_cost": float(self.discount_cost),
            "lift_multiplier": float(self.lift_multiplier),
            "has_custom_expected_margin_fn": self.expected_margin_fn is not None,
        }


def evaluate_targeting_decisions(
    y_true: np.ndarray | pd.Series,
    targeted: np.ndarray | pd.Series,
    expected_margin: np.ndarray | pd.Series,
    cost_matrix: CostMatrix,
) -> dict[str, float]:
    """Compute aggregate financial and targeting metrics for a boolean targeting vector."""
    y = np.asarray(y_true, dtype=int)
    t = np.asarray(targeted, dtype=bool)
    m = np.asarray(expected_margin, dtype=float)
    n = len(y)
    if n == 0 or not (n == len(t) == len(m)):
        raise ValueError("Inputs must be non-empty arrays of equal length")

    tp_mask = t & (y == 1)
    fp_mask = t & (y == 0)
    targeted_count = int(np.sum(t))
    tp_count = int(np.sum(tp_mask))
    fp_count = int(np.sum(fp_mask))
    total_positives = int(np.sum(y == 1))

    total_contact_cost = float(targeted_count * cost_matrix.contact_cost)
    total_discount_cost = float(tp_count * cost_matrix.discount_cost)
    total_spend = total_contact_cost + total_discount_cost
    total_incremental_margin = float(np.sum(cost_matrix.lift_multiplier * m[tp_mask]))
    net_profit = total_incremental_margin - total_spend

    precision = float(tp_count / targeted_count) if targeted_count > 0 else 0.0
    recall = float(tp_count / total_positives) if total_positives > 0 else 0.0
    roi = float(net_profit / total_spend) if total_spend > 0.0 else 0.0

    return {
        "n_customers": int(n),
        "targeted_count": targeted_count,
        "targeted_rate": float(targeted_count / n),
        "true_positives": tp_count,
        "false_positives": fp_count,
        "precision": precision,
        "recall": recall,
        "total_contact_cost": total_contact_cost,
        "total_discount_cost": total_discount_cost,
        "total_spend": total_spend,
        "total_incremental_margin": total_incremental_margin,
        "net_profit": net_profit,
        "profit_per_customer": float(net_profit / n),
        "roi": roi,
    }


def evaluate_policy_at_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    expected_margin: np.ndarray | pd.Series,
    cost_matrix: CostMatrix,
    threshold: float,
) -> dict[str, float]:
    """Apply probability threshold (`y_prob >= threshold`) and compute realized profit metrics."""
    p = np.asarray(y_prob, dtype=float)
    targeted = p >= threshold
    metrics = evaluate_targeting_decisions(y_true, targeted, expected_margin, cost_matrix)
    metrics["threshold"] = float(threshold)
    return metrics


@dataclass(frozen=True)
class ThresholdSweepResult:
    """Validation threshold-optimization result and full profit curve table."""

    optimal_threshold: float
    best_metrics: dict[str, float]
    profit_curve: pd.DataFrame


def sweep_profit_thresholds(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    expected_margin: np.ndarray | pd.Series,
    cost_matrix: CostMatrix,
    *,
    thresholds: Sequence[float] | np.ndarray | None = None,
) -> ThresholdSweepResult:
    """Sweep probability thresholds to maximize realized net profit strictly on validation data.

    Always includes `1.01` as a sentinel `target-none` option so unprofitable campaigns safely
    abstain rather than forcing negative-profit outreach.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    m = np.asarray(expected_margin, dtype=float)

    if len(y) == 0 or not (len(y) == len(p) == len(m)):
        raise ValueError("y_true, y_prob, and expected_margin must be non-empty equal-length arrays")
    if not np.isfinite(p).all():
        raise ValueError("y_prob must contain only finite values")

    grid = DEFAULT_THRESHOLD_GRID if thresholds is None else np.asarray(thresholds, dtype=float)
    if len(grid) == 0:
        raise ValueError("thresholds must be non-empty")

    unique_grid = np.unique(np.concatenate([grid, np.array([1.01])]))
    rows: list[dict[str, float]] = [
        evaluate_policy_at_threshold(y, p, m, cost_matrix, float(t)) for t in unique_grid
    ]
    curve_df = pd.DataFrame(rows)

    # Maximize net_profit; tie-break by lower total_spend, then higher threshold
    best_idx = max(
        range(len(rows)),
        key=lambda i: (
            round(rows[i]["net_profit"], 9),
            -rows[i]["total_spend"],
            rows[i]["threshold"],
        ),
    )
    best_row = dict(rows[best_idx])
    return ThresholdSweepResult(
        optimal_threshold=float(best_row["threshold"]),
        best_metrics=best_row,
        profit_curve=curve_df,
    )


@dataclass(frozen=True)
class PolicyComparisonResult:
    """Val-optimized threshold selection applied strictly out-of-sample on test across all policies."""

    cost_matrix: CostMatrix
    comparison_table: pd.DataFrame
    profit_curves: dict[str, pd.DataFrame]
    val_thresholds: dict[str, float]


def compare_profit_policies(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    model_predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    cost_matrix: CostMatrix,
    *,
    thresholds: Sequence[float] | np.ndarray | None = None,
) -> PolicyComparisonResult:
    """Compare target-none, target-all, baselines, and champion on test using val-selected thresholds."""
    val_margin = cost_matrix.compute_expected_margin(val_df)
    test_margin = cost_matrix.compute_expected_margin(test_df)

    y_val_arr = np.asarray(y_val, dtype=int)
    y_test_arr = np.asarray(y_test, dtype=int)

    rows: list[dict[str, Any]] = []
    curves: dict[str, pd.DataFrame] = {}
    val_thresholds: dict[str, float] = {}

    # 1. Target-None reference policy
    val_none = evaluate_targeting_decisions(
        y_val_arr, np.zeros(len(y_val_arr), dtype=bool), val_margin, cost_matrix
    )
    test_none = evaluate_targeting_decisions(
        y_test_arr, np.zeros(len(y_test_arr), dtype=bool), test_margin, cost_matrix
    )
    val_thresholds["target_none"] = 1.01
    rows.append(
        {
            "policy": "target_none",
            "val_threshold": 1.01,
            "val_net_profit": val_none["net_profit"],
            "val_targeted_rate": val_none["targeted_rate"],
            **{f"test_{k}": v for k, v in test_none.items()},
        }
    )

    # 2. Target-All reference policy
    val_all = evaluate_targeting_decisions(
        y_val_arr, np.ones(len(y_val_arr), dtype=bool), val_margin, cost_matrix
    )
    test_all = evaluate_targeting_decisions(
        y_test_arr, np.ones(len(y_test_arr), dtype=bool), test_margin, cost_matrix
    )
    val_thresholds["target_all"] = 0.0
    rows.append(
        {
            "policy": "target_all",
            "val_threshold": 0.0,
            "val_net_profit": val_all["net_profit"],
            "val_targeted_rate": val_all["targeted_rate"],
            **{f"test_{k}": v for k, v in test_all.items()},
        }
    )

    # 3. Model policies (threshold tuned strictly on validation, evaluated out-of-sample on test)
    for policy_name, (val_probs, test_probs) in model_predictions.items():
        sweep = sweep_profit_thresholds(
            y_val_arr,
            val_probs,
            val_margin,
            cost_matrix,
            thresholds=thresholds,
        )
        curves[policy_name] = sweep.profit_curve
        val_thresholds[policy_name] = sweep.optimal_threshold

        test_eval = evaluate_policy_at_threshold(
            y_test_arr,
            test_probs,
            test_margin,
            cost_matrix,
            threshold=sweep.optimal_threshold,
        )
        rows.append(
            {
                "policy": policy_name,
                "val_threshold": sweep.optimal_threshold,
                "val_net_profit": sweep.best_metrics["net_profit"],
                "val_targeted_rate": sweep.best_metrics["targeted_rate"],
                **{f"test_{k}": v for k, v in test_eval.items() if k != "threshold"},
            }
        )

    table = pd.DataFrame(rows)
    target_all_profit = float(test_all["net_profit"])
    table["test_profit_lift_vs_target_none"] = table["test_net_profit"]
    table["test_profit_lift_vs_target_all"] = table["test_net_profit"] - target_all_profit

    return PolicyComparisonResult(
        cost_matrix=cost_matrix,
        comparison_table=table,
        profit_curves=curves,
        val_thresholds=val_thresholds,
    )


def run_cost_sensitivity_analysis(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    model_predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    scenarios: Sequence[CostMatrix],
    *,
    champion_policy_name: str,
) -> pd.DataFrame:
    """Evaluate champion vs. target-all and logistic baseline across multiple cost scenarios."""
    records: list[dict[str, Any]] = []
    for scenario in scenarios:
        comp = compare_profit_policies(
            val_df,
            test_df,
            y_val,
            y_test,
            model_predictions,
            scenario,
        )
        tbl = comp.comparison_table.set_index("policy")
        champ = tbl.loc[champion_policy_name]
        all_row = tbl.loc["target_all"]
        lr_profit = (
            float(tbl.loc["logistic_regression", "test_net_profit"])
            if "logistic_regression" in tbl.index
            else np.nan
        )
        records.append(
            {
                "scenario": scenario.name,
                "contact_cost": scenario.contact_cost,
                "discount_cost": scenario.discount_cost,
                "lift_multiplier": scenario.lift_multiplier,
                "val_threshold": float(champ["val_threshold"]),
                "test_targeted_rate": float(champ["test_targeted_rate"]),
                "test_precision": float(champ["test_precision"]),
                "champion_test_profit": float(champ["test_net_profit"]),
                "champion_test_roi": float(champ["test_roi"]),
                "target_all_test_profit": float(all_row["test_net_profit"]),
                "logistic_test_profit": lr_profit,
                "lift_vs_target_all": float(champ["test_net_profit"] - all_row["test_net_profit"]),
                "lift_vs_logistic": (
                    float(champ["test_net_profit"] - lr_profit)
                    if np.isfinite(lr_profit)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(records)
