"""Explain the model: which features matter overall, and why ONE customer got their score.

uv run python -m churn.explain --model models/model.joblib --data data/processed/test.csv
uv run python -m churn.explain --customer C042-001372
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from churn.features import CATEGORICAL_FEATURES, FEATURES, ID_COLUMN, split_xy


def global_importance(model: Any, df: pd.DataFrame, n_repeats: int = 10, seed: int = 0):
    """Permutation importance: how much ROC AUC drops when one RAW column is shuffled.

    Works for any model, on the columns a business person knows (not one-hot columns).
    """
    X, y = split_xy(df)
    result = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=n_repeats, random_state=seed, n_jobs=-1
    )
    return pd.DataFrame(
        {"feature": X.columns, "auc_drop": result.importances_mean, "std": result.importances_std}
    ).sort_values("auc_drop", ascending=False, ignore_index=True)


def _original_feature(transformed_name: str) -> str:
    """Map a transformed column back to its raw feature.

    'numeric__tenure_months' -> 'tenure_months'; 'categorical__contract_two-year' -> 'contract'.
    """
    name = transformed_name.split("__", 1)[-1]
    for feature in CATEGORICAL_FEATURES:
        if name.startswith(feature + "_"):
            return feature
    return name


def _dense(matrix: Any) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def explain_customers(
    model: Any, background: pd.DataFrame, customers: pd.DataFrame
) -> list[dict[str, Any]]:
    """SHAP contributions of each feature to each customer's score.

    base_value + sum(contributions) = the model output, on the scale given by `scale`.
    """
    import shap  # training-only dependency: never in the serving image

    prep, clf = model[:-1], model.named_steps["model"]
    names = [_original_feature(n) for n in model.named_steps["preprocess"].get_feature_names_out()]
    xs = _dense(prep.transform(customers[FEATURES]))

    if hasattr(clf, "coef_"):  # linear model: exact SHAP values on the log-odds
        bg = _dense(prep.transform(background[FEATURES]))
        explainer = shap.LinearExplainer(clf, shap.maskers.Independent(bg, max_samples=len(bg)))
        values, base, scale = explainer.shap_values(xs), float(explainer.expected_value), "log-odds"
    else:  # trees: exact SHAP values on the probability of churn
        explainer = shap.TreeExplainer(clf)
        values = explainer.shap_values(xs)[..., 1]
        base, scale = float(np.ravel(explainer.expected_value)[1]), "probability"

    explanations = []
    for i, customer_id in enumerate(customers[ID_COLUMN]):
        # Add up the one-hot columns of a categorical feature: one number per feature.
        per_feature = pd.Series(values[i], index=names).groupby(level=0).sum()
        per_feature = per_feature.reindex(per_feature.abs().sort_values(ascending=False).index)
        explanations.append(
            {
                "customer_id": customer_id,
                "scale": scale,
                "base_value": round(base, 4),
                "output": round(base + float(per_feature.sum()), 4),
                "contributions": {k: round(float(v), 4) for k, v in per_feature.items()},
            }
        )
    return explanations


def main() -> None:
    parser = argparse.ArgumentParser(description="Global and local explanations of the model")
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--background", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--customer", help="customer id (default: the highest-risk customer)")
    parser.add_argument("--out", type=Path, default=Path("reports/explanations.json"))
    args = parser.parse_args()

    model = joblib.load(args.model)
    data = pd.read_csv(args.data)
    background = pd.read_csv(args.background).sample(300, random_state=0)

    importance = global_importance(model, data)
    print("Global importance (ROC AUC drop when the column is shuffled):")
    for row in importance.itertuples():
        print(f"  {row.feature:<18} {row.auc_drop:.4f} +/- {row.std:.4f}")

    if args.customer:
        customer = data[data[ID_COLUMN] == args.customer]
    else:
        proba = model.predict_proba(split_xy(data)[0])[:, 1]
        customer = data.iloc[[int(np.argmax(proba))]]
    local = explain_customers(model, background, customer)[0]

    print(f"\nWhy customer {local['customer_id']} got this score ({local['scale']} scale):")
    print(f"  base value       {local['base_value']:+.3f}")
    for feature, value in list(local["contributions"].items())[:5]:
        print(f"  {feature:<16} {value:+.3f}")
    print(f"  model output     {local['output']:+.3f}")

    args.out.parent.mkdir(exist_ok=True)
    report = {"global": importance.round(4).to_dict(orient="records"), "local": local}
    args.out.write_text(json.dumps(report, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
