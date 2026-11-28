"""Train the churn model on train.csv, evaluate it on test.csv, save it.

    uv run python -m churn.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from churn.config import load_params
from churn.features import FEATURES, build_pipeline, split_xy

MODEL_DIR = Path("models")


def main() -> None:
    params = load_params()
    processed = Path(params["data"]["processed_dir"])
    train = pd.read_csv(processed / "train.csv")
    test = pd.read_csv(processed / "test.csv")
    X_train, y_train = split_xy(train)
    X_test, y_test = split_xy(test)

    pipeline = build_pipeline(params["train"], params["seed"])
    pipeline.fit(X_train, y_train)

    # ROC AUC uses the probabilities: can the model RANK churners above the others?
    # Accuracy alone is misleading: predicting "nobody churns" is already ~73 % right.
    proba = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, proba)
    accuracy = accuracy_score(y_test, pipeline.predict(X_test))
    baseline = max(y_test.mean(), 1 - y_test.mean())  # always predict the majority class

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "model.joblib")
    metadata = {
        "model": params["train"]["model"],
        "features": FEATURES,
        "roc_auc": round(roc_auc, 4),
        "accuracy": round(accuracy, 4),
        "baseline_accuracy": round(baseline, 4),
        "train_rows": len(train),
        "test_rows": len(test),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(
        f"train: ROC AUC {roc_auc:.4f}, accuracy {accuracy:.4f} "
        f"(baseline {baseline:.4f}) -> {MODEL_DIR / 'model.joblib'}"
    )


if __name__ == "__main__":
    main()
