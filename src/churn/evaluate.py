"""Stage 3 of the pipeline: measure the model on the held-out test set.

Writes reports/metrics.json (read by `dvc metrics`) and FAILS when the ROC AUC is below
the quality gate, so a bad model can never reach the next step.

uv run python -m churn.evaluate
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from churn.config import load_params
from churn.features import split_xy

REPORTS_DIR = Path("reports")


def compute_metrics(model: Any, df: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    """ROC AUC on the probabilities; the other metrics on the 0/1 decision at `threshold`."""
    X, y = split_xy(df)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(y, proba),
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "accuracy": accuracy_score(y, pred),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def log_to_mlflow(run_id: str, metrics: dict[str, float]) -> None:
    """Add the test metrics to the run that trained the model: one run = the full story."""
    import mlflow  # imported here: the API (Day 3) reuses compute_metrics without MLflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    with mlflow.start_run(run_id=run_id):  # re-open the existing run
        mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})


def main() -> None:
    params = load_params()
    test = pd.read_csv(Path(params["data"]["processed_dir"]) / "test.csv")
    model = joblib.load("models/model.joblib")
    metrics = compute_metrics(model, test, params["evaluate"]["threshold"])

    REPORTS_DIR.mkdir(exist_ok=True)
    # newline="\n": the same bytes on Windows and Linux, so DVC and git agree on the hash.
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", newline="\n")
    run_id = json.loads(Path("models/metadata.json").read_text())["run_id"]
    log_to_mlflow(run_id, metrics)
    print("evaluate:", ", ".join(f"{k}={v}" for k, v in metrics.items()))

    gate = params["evaluate"]["min_roc_auc"]
    if metrics["roc_auc"] < gate:
        print(f"QUALITY GATE FAILED: roc_auc {metrics['roc_auc']} < {gate}", file=sys.stderr)
        sys.exit(1)  # non-zero exit code: dvc repro (and CI on Day 3) stop here


if __name__ == "__main__":
    main()
