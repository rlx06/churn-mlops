"""Shared test fixtures: objects that several tests need, built once.

pytest finds this file automatically. A test asks for a fixture just by naming it as an
argument: ``def test_x(customers): ...``.
"""

from __future__ import annotations

import json

import joblib
import pytest

from churn.data import generate_customers
from churn.features import FEATURES, build_pipeline, split_xy
from churn.prepare import clean

# Small and fast model settings: tests check behaviour, not the best possible score.
FAST_TRAIN_PARAMS = {
    "model": "random_forest",
    "random_forest": {"n_estimators": 60, "max_depth": 6, "min_samples_leaf": 5},
}


@pytest.fixture(scope="session")  # session: built once for the whole test run
def customers():
    """3000 synthetic customers (with the realistic defects: duplicates, missing totals)."""
    return generate_customers(3000, seed=1)


@pytest.fixture(scope="session")
def model(customers):
    """A small pipeline trained on the first 2000 clean customers."""
    df = clean(customers).head(2000)
    X, y = split_xy(df)
    return build_pipeline(FAST_TRAIN_PARAMS, seed=0).fit(X, y)


@pytest.fixture(scope="session")
def model_file(model, tmp_path_factory):
    """The model saved like train.py does, in a temporary folder (used from Lab 3.1)."""
    folder = tmp_path_factory.mktemp("models")
    joblib.dump(model, folder / "model.joblib")
    metadata = {"version": "test", "features": FEATURES}  # the API reports this version
    (folder / "metadata.json").write_text(json.dumps(metadata))
    return folder / "model.joblib"
