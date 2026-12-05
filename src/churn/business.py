"""From probabilities to a business decision: calibration, profit curve, call list size.

uv run python -m churn.business --model models/model.joblib --data data/processed/test.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from churn.config import load_params
from churn.features import split_xy


def calibration_table(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """For each probability bin: mean predicted probability vs observed churn rate.

    A calibrated model that says "30 %" is right about 30 % of the time.
    """
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(proba, edges) - 1, 0, bins - 1)  # proba = 1.0 goes in the last bin
    df = pd.DataFrame({"bin": idx, "proba": proba, "y": y})
    return df.groupby("bin").agg(
        predicted=("proba", "mean"), observed=("y", "mean"), count=("y", "size")
    )


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Mean gap |predicted - observed| over the bins, weighted by how many customers each has."""
    table = calibration_table(y, proba, bins)
    weights = table["count"] / table["count"].sum()
    return float((weights * (table["predicted"] - table["observed"]).abs()).sum())


def profit_curve(
    y: np.ndarray,
    proba: np.ndarray,
    call_cost: float,
    retained_value: float,
    success_rate: float,
) -> pd.DataFrame:
    """Profit of calling the k riskiest customers, for every k from 1 to n.

    Each call costs `call_cost`; each churner called stays with probability `success_rate`
    and is then worth `retained_value`.
    """
    order = np.argsort(-proba, kind="stable")  # riskiest first
    y_sorted = np.asarray(y)[order]
    k = np.arange(1, len(y_sorted) + 1)
    churners_called = np.cumsum(y_sorted)
    return pd.DataFrame(
        {
            "k": k,
            "threshold": proba[order],  # calling k customers = threshold at the k-th score
            "precision": churners_called / k,
            "recall": churners_called / max(int(np.sum(y)), 1),
            "profit": churners_called * success_rate * retained_value - k * call_cost,
        }
    )


def _row(curve: pd.DataFrame, i: int) -> dict[str, float]:
    r = curve.loc[i]
    return {
        "calls": int(r["k"]),
        "threshold": round(float(r["threshold"]), 4),
        "precision": round(float(r["precision"]), 4),
        "recall": round(float(r["recall"]), 4),
        "profit": round(float(r["profit"]), 1),
    }


def decide(y: np.ndarray, proba: np.ndarray, business: dict[str, Any]) -> dict[str, Any]:
    """How many customers to call: the best in theory, and the best the team can do."""
    curve = profit_curve(
        y, proba, business["call_cost"], business["retained_value"], business["success_rate"]
    )
    # Weekly capacity scaled to the size of this data set.
    capacity = int(round(len(y) * business["weekly_capacity"] / business["customer_base"]))
    within = curve[curve["k"] <= capacity]
    return {
        "unconstrained": _row(curve, int(curve["profit"].idxmax())),
        "capacity": capacity,
        "with_capacity": _row(curve, int(within["profit"].idxmax())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Business report of a churn model")
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/business.json"))
    args = parser.parse_args()

    business = load_params()["business"]
    model = joblib.load(args.model)
    X, y = split_xy(pd.read_csv(args.data))
    proba = model.predict_proba(X)[:, 1]

    report = {
        "brier_score": round(float(brier_score_loss(y, proba)), 4),
        "expected_calibration_error": round(expected_calibration_error(y, proba), 4),
        "mean_predicted": round(float(proba.mean()), 4),
        "observed_rate": round(float(np.mean(y)), 4),
        **decide(y, proba, business),
    }
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
