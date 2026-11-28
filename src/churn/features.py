"""Features and model: one scikit-learn Pipeline used for training AND for serving.

Putting every transformation inside the Pipeline fixes two bugs of the notebook:
- leakage: missing values were filled with a mean computed on ALL rows, test rows
  included, before the split;
- training/serving skew: the API would have had to copy the notebook code by hand.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The explicit list of inputs is a contract: a new column in the export is ignored,
# a missing one makes the pipeline fail loudly instead of silently changing the model.
NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
CATEGORICAL_FEATURES = ["contract", "payment_method", "internet_service"]
BINARY_FEATURES = ["is_senior"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET = "churn"
ID_COLUMN = "customer_id"

# Columns created by RatioFeatures (they go through the scaler with the numeric ones).
RATIO_FEATURES = ["avg_monthly_spend", "calls_per_year"]


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Fill the missing totals and add two ratio features.

    It learns nothing from the data (fit does nothing), so it cannot leak test information.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> RatioFeatures:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()  # never modify the caller's DataFrame
        # New customers have not been billed yet: their total is tenure x monthly price.
        estimate = X["tenure_months"] * X["monthly_charges"]
        X["total_charges"] = X["total_charges"].fillna(estimate)
        # clip(lower=1) avoids a division by zero for customers with tenure 0.
        months = X["tenure_months"].clip(lower=1)
        X["avg_monthly_spend"] = X["total_charges"] / months
        X["calls_per_year"] = X["support_calls"] / months * 12
        return X


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES + RATIO_FEATURES),
            # handle_unknown="ignore": an unseen category becomes all zeros, no crash.
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ]
    )


def build_model(train_params: dict[str, Any], seed: int) -> BaseEstimator:
    """Create the model named in params.yaml, with its hyperparameters and the seed."""
    name = train_params["model"]
    if name == "random_forest":
        return RandomForestClassifier(**train_params["random_forest"], random_state=seed, n_jobs=-1)
    if name == "logistic_regression":
        return LogisticRegression(**train_params["logistic_regression"], max_iter=1000)
    raise ValueError(f"unknown model {name!r} (expected random_forest or logistic_regression)")


def build_pipeline(train_params: dict[str, Any], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("ratios", RatioFeatures()),
            ("preprocess", build_preprocessor()),
            ("model", build_model(train_params, seed)),
        ]
    )


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the feature columns (in a fixed order) and the target."""
    return df[FEATURES], df[TARGET].to_numpy()
