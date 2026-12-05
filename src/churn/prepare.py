"""Clean the raw export and split it into a train set and a test set.

uv run python -m churn.prepare
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import load_params
from churn.features import ID_COLUMN, TARGET
from churn.schema import RAW_SCHEMA


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the rows exported twice (same customer id)."""
    return df.drop_duplicates(subset=ID_COLUMN).reset_index(drop=True)


def main() -> None:
    params = load_params()
    raw = pd.read_csv(params["data"]["raw_path"])
    # Fail fast: if the export breaks the contract, stop here and train nothing.
    # lazy=True collects EVERY problem before raising, instead of stopping at the first.
    df = RAW_SCHEMA.validate(clean(raw), lazy=True)

    # stratify: train and test keep the same churn rate.
    # random_state: the same customers land in the test set on every run and machine.
    train, test = train_test_split(
        df,
        test_size=params["data"]["test_size"],
        random_state=params["seed"],
        stratify=df[TARGET],
    )

    out = Path(params["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # lineterminator="\n": identical files (and DVC hashes) on Windows, macOS and Linux.
    train.to_csv(out / "train.csv", index=False, lineterminator="\n")
    test.to_csv(out / "test.csv", index=False, lineterminator="\n")
    print(f"prepare: {len(raw)} raw rows, train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    main()
