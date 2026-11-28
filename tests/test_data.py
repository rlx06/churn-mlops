"""Tests of the data: the generator, the contract, cleaning, splitting, quarantine."""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaErrors
from sklearn.model_selection import train_test_split

from churn.data import generate_customers
from churn.features import TARGET
from churn.prepare import clean
from churn.schema import RAW_SCHEMA, SCORING_SCHEMA, BatchError, check_batch, quarantine

# ---------- the generator ----------


def test_generator_is_deterministic():
    # Same seed, same data: the foundation of every reproducible result.
    pd.testing.assert_frame_equal(generate_customers(500, seed=3), generate_customers(500, seed=3))


def test_export_has_the_realistic_defects(customers):
    # The pipeline is built to handle these defects: if they vanished, the tests below
    # would no longer prove anything.
    assert customers["customer_id"].duplicated().any()
    assert customers["total_charges"].isna().any()


def test_churn_rate_is_plausible(customers):
    assert 0.15 <= customers[TARGET].mean() <= 0.40


def test_drift_raises_prices():
    before = generate_customers(2000, seed=5)["monthly_charges"].mean()
    after = generate_customers(2000, seed=5, drift=1.0)["monthly_charges"].mean()
    assert after > before + 10


# ---------- the contract ----------


def test_clean_data_respects_the_contract(customers):
    RAW_SCHEMA.validate(clean(customers), lazy=True)  # raises if anything is wrong


def test_duplicates_break_the_contract(customers):
    with pytest.raises(SchemaErrors):
        RAW_SCHEMA.validate(customers, lazy=True)  # not cleaned: duplicate customer ids


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("tenure_months", -1),
        ("monthly_charges", 1000.0),
        ("contract", "weekly"),
        ("is_senior", 2),
    ],
)
def test_contract_rejects_invalid_values(customers, column, bad_value):
    df = clean(customers).head(50).copy()
    df.loc[0, column] = bad_value
    with pytest.raises(SchemaErrors):
        RAW_SCHEMA.validate(df, lazy=True)


def test_contract_rejects_inconsistent_totals(customers):
    df = clean(customers).head(50).copy()
    df.loc[0, "tenure_months"] = 2
    df.loc[0, "total_charges"] = 50_000.0  # far more than 2 months could cost
    with pytest.raises(SchemaErrors):
        RAW_SCHEMA.validate(df, lazy=True)


# ---------- cleaning and splitting ----------


def test_clean_removes_duplicates(customers):
    cleaned = clean(customers)
    assert not cleaned["customer_id"].duplicated().any()
    assert len(cleaned) == 3000


def test_split_is_stratified(customers):
    df = clean(customers)
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])
    assert len(test) == 600
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.01


# ---------- scoring time: quarantine and batch checks ----------


def _scoring_batch(n: int = 200) -> pd.DataFrame:
    return generate_customers(n, seed=21, duplicates=False).drop(columns=[TARGET])


def test_quarantine_keeps_valid_rows_and_explains_invalid_ones():
    batch = _scoring_batch()
    batch.loc[3, "payment_method"] = "bitcoin"
    batch.loc[7, "support_calls"] = -1
    valid, invalid = quarantine(batch, SCORING_SCHEMA)
    assert len(valid) == 198
    assert list(invalid.index) == [3, 7]
    assert invalid["reason"].str.len().gt(0).all()


def test_missing_column_cannot_be_quarantined():
    # No single row is to blame: the whole batch is unusable, so the error is raised.
    with pytest.raises(SchemaErrors):
        quarantine(_scoring_batch().drop(columns=["contract"]))


def test_batch_checks():
    batch = _scoring_batch()
    check_batch(batch)  # a normal batch passes
    with pytest.raises(BatchError, match="only 10 rows"):
        check_batch(batch.head(10))
    with pytest.raises(BatchError, match="too empty"):
        check_batch(batch.assign(support_calls=None))
