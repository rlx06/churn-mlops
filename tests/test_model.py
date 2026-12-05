"""Tests of the MODEL's behaviour, not only of its score.

A metric says "worse"; a behavioural test says WHAT is wrong (Ribeiro et al., 2020,
"Beyond accuracy: behavioral testing of NLP models with CheckList"). Uses the small
`model` fixture of conftest.py, trained on the first 2,000 customers.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from churn.evaluate import compute_metrics
from churn.features import split_xy


@pytest.fixture(scope="module")
def test_set(customers):
    """1,000 customers the fixture model has never seen."""
    return customers.iloc[2000:]


# ---------- minimum performance ----------


def test_model_beats_the_quality_gate(model, test_set):
    assert compute_metrics(model, test_set)["roc_auc"] > 0.75  # min_roc_auc in params.yaml


def test_model_beats_a_trivial_baseline(model, test_set):
    # "Nobody churns" is already about 73 % right: the model must do at least as well.
    baseline = 1 - test_set["churn"].mean()
    assert compute_metrics(model, test_set)["accuracy"] >= baseline


def test_probabilities_are_valid(model, test_set):
    X, _ = split_xy(test_set)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (len(test_set),)
    assert ((proba >= 0) & (proba <= 1)).all()


# ---------- invariance: what must NOT change the prediction ----------


def test_invariance_to_customer_id(model, test_set):
    df = test_set.head(20).copy()
    before = model.predict_proba(split_xy(df)[0])[:, 1]
    df["customer_id"] = "SOMEONE-ELSE"
    after = model.predict_proba(split_xy(df)[0])[:, 1]
    np.testing.assert_allclose(before, after)


# ---------- directional: what must move the prediction in a known direction ----------


def test_more_support_calls_increase_churn_risk(model, test_set):
    df = test_set.head(200).copy()
    before = model.predict_proba(split_xy(df)[0])[:, 1].mean()
    df["support_calls"] += 5
    after = model.predict_proba(split_xy(df)[0])[:, 1].mean()
    assert after > before


def test_two_year_contract_lowers_churn_risk(model, test_set):
    df = test_set.head(200).copy()
    monthly = model.predict_proba(split_xy(df.assign(contract="month-to-month"))[0])[:, 1]
    two_year = model.predict_proba(split_xy(df.assign(contract="two-year"))[0])[:, 1]
    assert monthly.mean() > two_year.mean()


# ---------- robustness ----------


def test_missing_total_charges_is_handled(model, test_set):
    df = test_set.head(5).copy()
    df["total_charges"] = np.nan  # new customers are not billed yet
    assert not np.isnan(model.predict_proba(split_xy(df)[0])).any()


# ---------- slices and fairness ----------


def test_no_large_gap_between_seniors_and_others(model, test_set):
    # A good average can hide a group for which the model is much worse.
    X, y = split_xy(test_set)
    proba = model.predict_proba(X)[:, 1]
    senior = test_set["is_senior"].to_numpy() == 1
    gap = roc_auc_score(y[senior], proba[senior]) - roc_auc_score(y[~senior], proba[~senior])
    assert abs(gap) < 0.10  # the senior slice is small (~150 customers): a wide tolerance


def test_equal_opportunity_for_seniors(model, test_set):
    # Among customers who really churn, seniors and others must be flagged equally often.
    X, y = split_xy(test_set)
    called = model.predict_proba(X)[:, 1] >= 0.5
    churner = y == 1
    senior = test_set["is_senior"].to_numpy() == 1
    gap = called[churner & senior].mean() - called[churner & ~senior].mean()
    assert abs(gap) < 0.10
