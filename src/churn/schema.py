"""The data contract: what a valid customer export looks like, written as code.

Two ways to use it:
- training (prepare.py): one bad row is a bug upstream, so we FAIL FAST and train nothing;
- scoring (Day 3 API / batch): we cannot refuse a whole batch of customers for one bad row,
  so we QUARANTINE the invalid rows, score the valid ones and keep the others for review.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from churn.data import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS


def _total_is_consistent(df: pd.DataFrame) -> pd.Series:
    """A customer cannot have paid much more than tenure x monthly price.

    Past prices varied by +/- 5 %, so we allow 10 % (+1 for rounding). A missing total is
    allowed: new customers have not been billed yet.
    """
    limit = df["tenure_months"] * df["monthly_charges"] * 1.10 + 1
    return df["total_charges"].isna() | (df["total_charges"] <= limit)


RAW_SCHEMA = pa.DataFrameSchema(
    {
        "customer_id": pa.Column(str, unique=True),
        "tenure_months": pa.Column(int, pa.Check.in_range(0, 72)),
        # Strictly positive, like the API (src/churn/api.py): a 0 EUR subscription is an error.
        "monthly_charges": pa.Column(float, pa.Check.in_range(0, 500, include_min=False)),
        "total_charges": pa.Column(float, pa.Check.ge(0), nullable=True),
        # The allowed values are imported from data.py: one definition for everyone.
        "contract": pa.Column(str, pa.Check.isin(CONTRACTS)),
        "payment_method": pa.Column(str, pa.Check.isin(PAYMENT_METHODS)),
        "internet_service": pa.Column(str, pa.Check.isin(INTERNET_SERVICES)),
        "support_calls": pa.Column(int, pa.Check.ge(0)),
        "is_senior": pa.Column(int, pa.Check.isin([0, 1])),
        "churn": pa.Column(int, pa.Check.isin([0, 1])),
    },
    # A rule about several columns at once ("table-level" check).
    checks=pa.Check(_total_is_consistent, name="total_charges_consistent"),
    coerce=True,  # convert "33" (text) to 33 (int) before checking; fail if impossible
    strict=True,  # an unexpected extra column is an error, not silently ignored
)

# At scoring time the label does not exist yet: same contract without the churn column.
SCORING_SCHEMA = RAW_SCHEMA.remove_columns(["churn"])


class BatchError(ValueError):
    """The whole batch is unusable (too small, too empty): do not score it at all."""


def check_batch(df: pd.DataFrame, min_rows: int = 100, max_missing: float = 0.05) -> None:
    """Checks on the batch as a whole, that a row-by-row contract cannot see."""
    if len(df) < min_rows:
        raise BatchError(f"only {len(df)} rows (minimum {min_rows})")
    missing = df.isna().mean()
    # total_charges is allowed to be missing for new customers, so it is not checked here.
    too_empty = missing.drop(labels=["total_charges"], errors="ignore")
    too_empty = too_empty[too_empty > max_missing]
    if not too_empty.empty:
        detail = ", ".join(f"{col} {share:.0%}" for col, share in too_empty.items())
        raise BatchError(f"columns too empty (more than {max_missing:.0%} missing): {detail}")


def quarantine(
    df: pd.DataFrame, schema: pa.DataFrameSchema = SCORING_SCHEMA
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a batch into (valid rows, invalid rows + a 'reason' column).

    If the problem is not about rows (a column is missing, for example), no row can be
    saved: the error is raised again.
    """
    try:
        return schema.validate(df, lazy=True), df.iloc[0:0].assign(reason=pd.Series(dtype=str))
    except SchemaErrors as err:
        failures = err.failure_cases
        # Failures without a row index are about the table itself (missing column...).
        if failures["index"].isna().any():
            raise
        failures = failures.assign(index=failures["index"].astype(int))
        # A table-level rule is reported once per column: name it "table" instead.
        where = failures["column"].where(failures["schema_context"] == "Column", "table")
        reasons = (
            failures.assign(reason=where + ": " + failures["check"])
            .groupby("index")["reason"]
            .agg(lambda r: "; ".join(sorted(set(r))))
        )
        bad = df.index.isin(reasons.index)
        invalid = df[bad].assign(reason=reasons)
        valid = schema.validate(df[~bad], lazy=True)  # coerce the valid rows to clean types
        return valid, invalid
