"""Tests of the drift detectors (Lab 4.2): they must stay quiet on a normal week
and fire on a real change, otherwise nobody trusts them."""

import numpy as np
import pandas as pd

from churn.data import generate_customers
from churn.evaluate import compute_metrics
from churn.monitoring import (
    domain_classifier_drift,
    drift_report,
    estimate_performance,
    psi_categorical,
    psi_numeric,
)


def test_psi_is_near_zero_for_the_same_distribution():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(a, b) < 0.02


def test_psi_detects_a_shift_of_one_standard_deviation():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(1, 1, 5000))
    assert psi_numeric(a, b) > 0.2


def test_psi_detects_a_new_category():
    reference = pd.Series(["x"] * 500 + ["y"] * 500)
    current = pd.Series(["x"] * 400 + ["y"] * 300 + ["z"] * 300)
    assert psi_categorical(reference, current) > 0.2


def test_a_normal_week_is_not_flagged():
    report = drift_report(generate_customers(3000, seed=1), generate_customers(600, seed=2))
    assert report["dataset_drift"] is False


def test_a_price_increase_is_flagged():
    report = drift_report(
        generate_customers(3000, seed=1), generate_customers(600, seed=2, drift=1.0)
    )
    assert "monthly_charges" in report["drifted_features"]
    assert report["dataset_drift"] is True


def test_domain_classifier_cannot_separate_two_normal_samples():
    result = domain_classifier_drift(
        generate_customers(1500, seed=1), generate_customers(800, seed=2)
    )
    assert result["domain_auc"] < 0.6
    assert result["drift"] is False


def test_domain_classifier_points_at_the_price_increase():
    result = domain_classifier_drift(
        generate_customers(1500, seed=1), generate_customers(800, seed=2, drift=1.0)
    )
    assert result["drift"] is True
    top = [item["feature"] for item in result["top_features"]]
    assert "monthly_charges" in top or "support_calls" in top


def test_estimated_performance_is_close_without_drift(model):
    week = generate_customers(3000, seed=31, duplicates=False)
    estimate = estimate_performance(model, week)
    real = compute_metrics(model, week)
    assert abs(estimate["expected_precision"] - real["precision"]) < 0.05
    assert abs(estimate["expected_churn_rate"] - week["churn"].mean()) < 0.03
