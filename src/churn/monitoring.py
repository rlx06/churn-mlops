"""Drift and performance report for one week of production data (Lab 4.2).

    uv run python -m churn.monitoring --current data/production/labeled_8.csv \
        --model models/champion/model.joblib --out reports/drift-week8.json

Three kinds of signal, from cheapest to most reliable:
1. Data drift, WITHOUT labels: does each feature still look like the training data?
   PSI per feature (decision) + KS / chi-squared p-values (information only).
   Optional: a domain classifier for drift that spans several features (--multivariate),
   and an estimate of precision/recall from the model's own probabilities (--estimate).
2. Real performance, WITH labels (they arrive weeks later): ROC AUC on the week vs offline.
3. A recommendation: retrain when the dataset drifted, performance degraded, or the
   domain classifier separates training and current data.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from churn.evaluate import compute_metrics
from churn.features import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    RatioFeatures,
    build_preprocessor,
)

EPS = 1e-6  # added to every share before the logarithm: an empty bin would give log(0)


# ---------- 1. data drift, feature by feature ----------


def _psi(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    """PSI = sum over bins of (current - reference) * ln(current / reference)."""
    ref_share = ref_share + EPS
    cur_share = cur_share + EPS
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI of a numeric feature, with bins = deciles of the REFERENCE (10 % of it in each)."""
    ref = reference.dropna().to_numpy()
    cur = current.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))  # unique: ties merge bins
    edges[0], edges[-1] = -np.inf, np.inf  # values outside the training range still count
    ref_share = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_share = np.histogram(cur, bins=edges)[0] / len(cur)
    return _psi(ref_share, cur_share)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI of a categorical feature: one bin per category, a NEW category gets its own bin."""
    categories = sorted(set(reference.dropna()) | set(current.dropna()))
    ref_share = reference.value_counts(normalize=True).reindex(categories, fill_value=0)
    cur_share = current.value_counts(normalize=True).reindex(categories, fill_value=0)
    return _psi(ref_share.to_numpy(), cur_share.to_numpy())


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    psi_threshold: float = 0.2,
    share_threshold: float = 0.25,
) -> dict[str, Any]:
    """PSI per feature (> 0.2 = drift) and dataset drift (>= 25 % of the features drifted).

    The p-values are kept for information only: with thousands of rows they are ~0 even
    for differences that do not matter, so the decision uses the PSI, an effect size.
    """
    features: dict[str, dict[str, Any]] = {}
    for name in NUMERIC_FEATURES:
        psi = psi_numeric(reference[name], current[name])
        ks = stats.ks_2samp(reference[name].dropna(), current[name].dropna())
        features[name] = {
            "psi": round(psi, 4),
            "ks_p_value": round(float(ks.pvalue), 4),
            "reference_mean": round(float(reference[name].mean()), 3),
            "current_mean": round(float(current[name].mean()), 3),
            "drift": psi > psi_threshold,
        }
    for name in CATEGORICAL_FEATURES:
        psi = psi_categorical(reference[name], current[name])
        table = pd.crosstab(
            np.r_[np.zeros(len(reference)), np.ones(len(current))],
            np.r_[reference[name].to_numpy(), current[name].to_numpy()],
        )
        chi2_p = stats.chi2_contingency(table).pvalue
        features[name] = {
            "psi": round(psi, 4),
            "chi2_p_value": round(float(chi2_p), 4),
            "drift": psi > psi_threshold,
        }
    drifted = [name for name, result in features.items() if result["drift"]]
    share = len(drifted) / len(features)
    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drifted_features": drifted,
        "drift_share": round(share, 4),
        "dataset_drift": share >= share_threshold,
        "features": features,
    }


# ---------- 2. drift across several features at once (advanced) ----------


def domain_classifier_drift(
    reference: pd.DataFrame, current: pd.DataFrame, seed: int = 0, threshold: float = 0.6
) -> dict[str, Any]:
    """Can a model tell training rows (0) from current rows (1)?

    ROC AUC ~0.5: the two samples look the same. Above `threshold`: something changed,
    possibly a COMBINATION of features that no single PSI sees. The most important
    features of that classifier tell where to look.
    """
    X = pd.concat([reference[FEATURES], current[FEATURES]], ignore_index=True)
    y = np.r_[np.zeros(len(reference)), np.ones(len(current))]
    classifier = Pipeline(
        [
            ("ratios", RatioFeatures()),
            ("prep", build_preprocessor()),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=6,
                    random_state=seed,
                    class_weight="balanced",  # the two samples have different sizes
                    n_jobs=-1,
                ),
            ),
        ]
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    auc = float(cross_val_score(classifier, X, y, cv=folds, scoring="roc_auc").mean())
    classifier.fit(X, y)
    names = [n.split("__", 1)[-1] for n in classifier.named_steps["prep"].get_feature_names_out()]
    importances = classifier.named_steps["forest"].feature_importances_
    top = sorted(zip(names, importances, strict=True), key=lambda item: -item[1])[:3]
    return {
        "domain_auc": round(auc, 4),
        "drift": auc > threshold,
        "top_features": [{"feature": n, "importance": round(float(i), 3)} for n, i in top],
    }


# ---------- 3. performance, with and without labels ----------


def performance_report(
    model: Any, labeled: pd.DataFrame, reference_auc: float | None = None, max_drop: float = 0.05
) -> dict[str, Any]:
    """The real metrics on a labeled week; degraded = ROC AUC more than 0.05 below offline."""
    report: dict[str, Any] = {
        "metrics": compute_metrics(model, labeled),
        "actual_churn_rate": round(float(labeled["churn"].mean()), 4),
    }
    if reference_auc is not None:
        report["reference_roc_auc"] = reference_auc
        report["degraded"] = report["metrics"]["roc_auc"] < reference_auc - max_drop
    return report


def estimate_performance(model: Any, current: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Precision, recall and churn rate expected IF the probabilities are still calibrated.

    No labels needed. After concept drift the probabilities are wrong, so the estimate is
    too optimistic: a big gap with the real metrics, later, is itself a drift signal.
    """
    proba = model.predict_proba(current[FEATURES])[:, 1]
    flagged = proba[proba >= threshold]
    return {
        "expected_precision": round(float(flagged.mean()) if len(flagged) else 0.0, 4),
        "expected_recall": round(float(flagged.sum() / proba.sum()), 4),
        "expected_churn_rate": round(float(proba.mean()), 4),
    }


# ---------- command line ----------


def load_table(path: Path) -> pd.DataFrame:
    """A labeled CSV week, or the API's JSON-lines prediction log."""
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift and performance report for one week.")
    parser.add_argument("--reference", default="data/processed/train.csv")
    parser.add_argument("--current", required=True, help="labeled_<seed>.csv or a .jsonl log")
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--metrics", default="reports/metrics.json", help="offline ROC AUC")
    parser.add_argument("--out", default="reports/drift.json")
    parser.add_argument("--multivariate", action="store_true", help="add a domain classifier")
    parser.add_argument("--estimate", action="store_true", help="estimate metrics, no labels")
    parser.add_argument("--fail-on-drift", action="store_true", help="exit 1 if retrain")
    args = parser.parse_args()

    reference = load_table(Path(args.reference))
    current = load_table(Path(args.current))
    report: dict[str, Any] = {"drift": drift_report(reference, current)}

    print(f"{'feature':<18}{'PSI':>8}  drift")
    for name, result in report["drift"]["features"].items():
        print(f"{name:<18}{result['psi']:>8.3f}  {'YES' if result['drift'] else '-'}")
    drift = report["drift"]
    print(f"dataset drift: {drift['dataset_drift']} ({drift['drift_share']:.0%} of features)")
    retrain = drift["dataset_drift"]

    if args.multivariate:
        domain = domain_classifier_drift(reference, current)
        report["multivariate"] = domain
        top = ", ".join(item["feature"] for item in domain["top_features"])
        print(
            f"multivariate drift: {domain['drift']} (domain classifier AUC "
            f"{domain['domain_auc']}, most telling features: {top})"
        )
        retrain = retrain or domain["drift"]

    model = joblib.load(args.model)
    if args.estimate:
        estimate = estimate_performance(model, current)
        report["estimate"] = estimate
        print(
            f"estimated without labels: precision {estimate['expected_precision']}, "
            f"recall {estimate['expected_recall']}, "
            f"churn rate {estimate['expected_churn_rate']}"
        )

    if "churn" in current.columns:  # the labels have arrived: measure for real
        reference_auc = json.loads(Path(args.metrics).read_text())["roc_auc"]
        performance = performance_report(model, current, reference_auc)
        report["performance"] = performance
        print(
            f"roc_auc on current data: {performance['metrics']['roc_auc']} "
            f"(offline: {reference_auc}) degraded: {performance['degraded']}"
        )
        retrain = retrain or performance["degraded"]

    report["retrain_recommended"] = bool(retrain)
    print(f"RECOMMENDATION: {'retrain the model' if retrain else 'no action needed'}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    if args.fail_on_drift and retrain:
        sys.exit(1)  # for a scheduled job or CI: a red run when action is needed


if __name__ == "__main__":
    main()
