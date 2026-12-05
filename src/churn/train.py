"""Stage 2 of the pipeline: train the model (experiment tracking is added in Lab 2.2).

uv run python -m churn.train
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from churn.config import load_params
from churn.features import build_pipeline, split_xy

MODEL_DIR = Path("models")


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


def main() -> None:
    params = load_params()
    train = pd.read_csv(Path(params["data"]["processed_dir"]) / "train.csv")
    pipeline, cv_auc = train_model(train, params)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "model.joblib")
    print(f"train: {params['train']['model']} cv_roc_auc={cv_auc:.4f}")


if __name__ == "__main__":
    main()
