"""Tests of the business report: calibration, profit curve and the capacity constraint."""

from __future__ import annotations

import numpy as np

from churn.business import decide, expected_calibration_error, profit_curve
from churn.features import split_xy

BUSINESS = {  # copied from params.yaml: a test must not change when someone edits the params
    "call_cost": 5.0,
    "retained_value": 300.0,
    "success_rate": 0.3,
    "weekly_capacity": 300,
    "customer_base": 5000,
}


def test_perfectly_calibrated_probabilities_have_a_small_error():
    rng = np.random.default_rng(0)
    proba = rng.uniform(0, 1, 50_000)
    y = rng.binomial(1, proba)  # each customer churns exactly with its probability
    assert expected_calibration_error(y, proba) < 0.01


def test_overconfident_probabilities_have_a_large_error():
    rng = np.random.default_rng(0)
    proba = rng.uniform(0, 1, 10_000)  # says anything from 0 % to 100 %...
    y = rng.binomial(1, 0.5, 10_000)  # ...but the truth is always 50 %
    assert expected_calibration_error(y, proba) > 0.2


def test_profit_curve_by_hand():
    y = np.array([1, 0, 1, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.1])
    curve = profit_curve(y, proba, call_cost=5, retained_value=300, success_rate=0.3)
    # Calling the 3 riskiest: 2 churners x 0.3 x 300 = 180 euros, minus 3 calls x 5 = 165.
    assert curve.loc[2, "profit"] == 165.0
    assert curve["recall"].iloc[-1] == 1.0  # calling everybody reaches every churner


def test_capacity_is_respected(model, customers):
    X, y = split_xy(customers.iloc[2000:])
    proba = model.predict_proba(X)[:, 1]
    decision = decide(y, proba, BUSINESS)
    assert decision["with_capacity"]["calls"] <= decision["capacity"]
    assert decision["with_capacity"]["profit"] <= decision["unconstrained"]["profit"]


def test_identical_models_are_not_different(model, customers):
    from churn.stats import paired_bootstrap

    X, y = split_xy(customers.iloc[2000:])
    proba = model.predict_proba(X)[:, 1]
    result = paired_bootstrap(y, proba, proba, n_resamples=200)
    assert result["difference"] == 0
    assert result["ci_low"] <= 0 <= result["ci_high"]


def test_a_clearly_better_model_is_detected(model, customers):
    from churn.stats import paired_bootstrap

    X, y = split_xy(customers.iloc[2000:])
    good = model.predict_proba(X)[:, 1]
    random = np.random.default_rng(0).uniform(0, 1, len(y))  # a model that guesses
    result = paired_bootstrap(y, random, good, n_resamples=200)
    assert result["ci_low"] > 0.2
    assert result["prob_b_better"] == 1.0
