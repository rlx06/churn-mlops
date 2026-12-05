"""Hyperparameter search with Optuna, every trial tracked in MLflow.

uv run python -m churn.tune --trials 20

The best parameters are written to reports/best_params.yaml. They are NEVER applied
automatically: a human reads them, copies what is worth it into params.yaml, and runs
`dvc repro`, so the model in git always comes from a reviewed decision.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy


def suggest(trial: Any) -> dict[str, Any]:
    """A conditional search space: first the algorithm, then ITS hyperparameters.

    The result has the same nested shape as the `train` section of params.yaml.
    """
    model = trial.suggest_categorical("model", ["logistic_regression", "random_forest"])
    if model == "logistic_regression":
        # log=True: tries 0.001, 0.01, 0.1, 1, 10 as often as each other.
        hyper = {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    else:
        hyper = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }
    return {"model": model, model: hyper}


def main() -> None:
    import mlflow  # training-only tools: never needed by the API
    import optuna

    parser = argparse.ArgumentParser(description="Optuna hyperparameter search")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    params = load_params()
    # Only the TRAINING set: the test set is kept for the final check of the chosen model.
    train = pd.read_csv(Path(params["data"]["processed_dir"]) / "train.csv")
    X, y = split_xy(train)
    # The same 5 folds for every trial: differences come from the parameters, not the luck
    # of the split.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(params["mlflow"]["experiment"] + "-tuning")

    def objective(trial: Any) -> float:
        train_params = suggest(trial)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            pipeline = build_pipeline(train_params, params["seed"])
            auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc").mean()
            mlflow.log_params(trial.params)
            mlflow.log_metric("cv_roc_auc", auc)
        return float(auc)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with mlflow.start_run(run_name="optuna-search"):  # parent run: one search = one row
        # A seeded sampler: the same search gives the same trials on every machine.
        sampler = optuna.samplers.TPESampler(seed=params["seed"])
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=args.trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_roc_auc", study.best_value)

    # Optuna returns a flat dict ({"model": ..., "C": ...}): reshape it like params.yaml.
    best = dict(study.best_params)
    model = best.pop("model")
    result = {"model": model, model: best}
    out = Path("reports/best_params.yaml")
    out.parent.mkdir(exist_ok=True)
    out.write_text(yaml.safe_dump({"train": result}, sort_keys=False), newline="\n")
    print(f"best cv_roc_auc={study.best_value:.4f} with {result}")


if __name__ == "__main__":
    main()
