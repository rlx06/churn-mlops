"""Property-based tests: instead of a few examples written by hand, Hypothesis generates
hundreds of valid customers (including the weird edge cases) and checks that a PROPERTY
holds for every one of them. When it finds a failure, it shrinks it to the simplest case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from churn.data import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS
from churn.features import RATIO_FEATURES, RatioFeatures


@st.composite
def valid_customers(draw):
    """One customer that respects the data contract (any valid combination)."""
    tenure = draw(st.integers(0, 72))
    monthly = draw(st.floats(0, 500, exclude_min=True, allow_nan=False))  # > 0, as the contract
    # New customers (tenure 0) have no total yet; the others paid about tenure x monthly.
    total = None if tenure == 0 else draw(st.floats(0, tenure * monthly * 1.10 + 1))
    return {
        "customer_id": "C000-000000",
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": total,
        "contract": draw(st.sampled_from(CONTRACTS)),
        "payment_method": draw(st.sampled_from(PAYMENT_METHODS)),
        "internet_service": draw(st.sampled_from(INTERNET_SERVICES)),
        "support_calls": draw(st.integers(0, 30)),
        "is_senior": draw(st.integers(0, 1)),
    }


@settings(max_examples=200, deadline=None)
@given(st.lists(valid_customers(), min_size=1, max_size=20))
def test_ratio_features_are_always_finite(rows):
    # NaN or infinity here would crash the scaler or silently corrupt predictions.
    # Remove the clip(lower=1) in RatioFeatures and Hypothesis finds tenure = 0 at once.
    out = RatioFeatures().transform(pd.DataFrame(rows))
    values = out[[*RATIO_FEATURES, "total_charges"]].to_numpy(dtype=float)
    assert np.isfinite(values).all()


@pytest.fixture(scope="module")
def api(model_file):
    from fastapi.testclient import TestClient

    from churn.api import create_app

    with TestClient(create_app(model_path=model_file)) as client:
        yield client


@settings(max_examples=100, deadline=None)
@given(customers=st.lists(valid_customers(), min_size=1, max_size=10))
def test_api_accepts_every_valid_customer(api, customers):
    # Any customer that the data contract accepts, the API must accept too (and score).
    response = api.post("/predict", json={"customers": customers})
    assert response.status_code == 200, response.text
    probabilities = [p["churn_probability"] for p in response.json()["predictions"]]
    assert len(probabilities) == len(customers)
    assert all(0 <= p <= 1 for p in probabilities)


def test_psi_of_a_sample_with_itself_is_zero():
    pytest.importorskip("churn.monitoring", reason="churn.monitoring is written in Lab 4.2")
