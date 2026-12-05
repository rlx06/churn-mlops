"""Tests of the explanations: they must rank real signals first and add up exactly."""

from __future__ import annotations

import numpy as np
import pytest

from churn.explain import explain_customers, global_importance
from churn.features import FEATURES, RATIO_FEATURES, build_pipeline, split_xy


def test_permutation_importance_ranks_the_strong_signals_first(model, customers):
    importance = global_importance(model, customers.iloc[2000:], n_repeats=3)
    top3 = set(importance["feature"].head(3))
    assert {"contract", "tenure_months"} <= top3  # the two strongest effects of the generator
    senior = importance.set_index("feature").loc["is_senior", "auc_drop"]
    assert senior < 0.02  # a weak effect must not look important


def test_shap_contributions_add_up_to_the_prediction(customers):
    pytest.importorskip("shap")
    lr = {"model": "logistic_regression", "logistic_regression": {"C": 1.0}}
    train = customers.drop_duplicates("customer_id").head(2000)
    model = build_pipeline(lr, seed=0).fit(*split_xy(train))
    rows = customers.iloc[2000:2005]

    explanations = explain_customers(model, train.sample(200, random_state=0), rows)
    proba = model.predict_proba(split_xy(rows)[0])[:, 1]
    log_odds = np.log(proba / (1 - proba))
    for explanation, expected in zip(explanations, log_odds, strict=True):
        # SHAP's promise: base value + contributions = the model's output, exactly.
        assert explanation["output"] == pytest.approx(expected, abs=1e-3)
        assert set(explanation["contributions"]) <= set(FEATURES + RATIO_FEATURES)
