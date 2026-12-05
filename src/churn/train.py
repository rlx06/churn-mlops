"""Stage 2 of the pipeline: train the model and record the run in MLflow.

uv run python -m churn.train
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from churn.config import load_params
from churn.features import FEATURES, build_pipeline, split_xy

MODEL_DIR = Path("models")

# MLflow saves scikit-learn models with skops, which refuses to load unknown classes
# (a pickle can run any code). These are our own classes, so we declare them trusted.
TRUSTED_TYPES = ["churn.features.RatioFeatures", "sklearn.tree._tree.Tree"]


def train_model(train: pd.DataFrame, params: dict[str, Any]) -> tuple[Pipeline, float]:
    """Return the pipeline fitted on all the training data and its 5-fold CV ROC AUC.

    The cross-validation only uses the training set: the test set stays untouched until
    the evaluate stage, so it remains an honest estimate.
    """
    X, y = split_xy(train)
    pipeline = build_pipeline(params["train"], params["seed"])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])
    cv_auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc").mean()
    pipeline.fit(X, y)  # cross_val_score fitted copies: fit the real one on everything
    return pipeline, float(cv_auc)


def git_commit() -> str:
    """The commit of the code that trained the model, to find it again later."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main() -> None:
    params = load_params()
    train = pd.read_csv(Path(params["data"]["processed_dir"]) / "train.csv")
    algorithm = params["train"]["model"]
    hyperparams = params["train"][algorithm]

    # MLFLOW_TRACKING_URI lets a team point at a shared server; locally, a SQLite file.
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(params["mlflow"]["experiment"])

    with mlflow.start_run(run_name=algorithm) as run:  # everything below goes to ONE run
        pipeline, cv_auc = train_model(train, params)
        # Same names as the keys of params.yaml, so runs are easy to filter and compare.
        mlflow.log_params({"model": algorithm, "seed": params["seed"], **hyperparams})
        mlflow.log_metric("cv_roc_auc", cv_auc)
        mlflow.set_tags({"git_commit": git_commit(), "stage": "train"})
        # Record WHICH data trained the model (with a digest of its content).
        mlflow.log_input(mlflow.data.from_pandas(train, name="train"), context="training")

        X, _ = split_xy(train)
        # The signature is the input/output contract of the model (columns and types).
        signature = infer_signature(X, pipeline.predict_proba(X)[:, 1])
        logged = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=X.head(3),
            skops_trusted_types=TRUSTED_TYPES,
        )

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "model.joblib")
    metadata = {
        "model_name": params["mlflow"]["model_name"],
        "algorithm": algorithm,
        "run_id": run.info.run_id,
        "model_uri": logged.model_uri,
        "cv_roc_auc": round(cv_auc, 4),
        "train_rows": len(train),
        "git_commit": git_commit(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features": FEATURES,
    }
    # newline="\n": the same bytes on every OS (the file is committed to git).
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", newline="\n")
    print(f"train: {algorithm} cv_roc_auc={cv_auc:.4f} run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
