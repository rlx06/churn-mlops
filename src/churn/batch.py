"""Weekly batch scoring: the call list for the retention team.

uv run python -m churn.batch --input data/production/week.csv --output reports/scores.csv

The whole batch is refused if it is broken (check_batch); invalid rows are quarantined
with the reason; valid rows are scored and sorted, highest risk first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from churn.features import FEATURES
from churn.schema import check_batch, quarantine


def score(model, customers: pd.DataFrame, version: str | None) -> pd.DataFrame:
    """Churn probability per customer, riskiest first (the order the team calls in)."""
    proba = model.predict_proba(customers[FEATURES])[:, 1]
    scores = pd.DataFrame(
        {
            "customer_id": customers["customer_id"].to_numpy(),
            "churn_probability": proba.round(4),
            "model_version": version,
        }
    )
    return scores.sort_values("churn_probability", ascending=False, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a weekly batch of customers")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, default=Path("reports/quarantine.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/champion/model.joblib"))
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    check_batch(raw)  # whole-batch checks: too few rows, columns too empty -> BatchError
    valid, invalid = quarantine(raw[["customer_id", *FEATURES]])

    model = joblib.load(args.model)
    meta_file = args.model.with_name("metadata.json")
    version = json.loads(meta_file.read_text()).get("version") if meta_file.exists() else None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    score(model, valid, version).to_csv(args.output, index=False, lineterminator="\n")
    args.quarantine.parent.mkdir(parents=True, exist_ok=True)
    invalid.to_csv(args.quarantine, index=False, lineterminator="\n")
    print(
        f"batch: {len(valid)} scored ({args.output.as_posix()}), "
        f"{len(invalid)} quarantined ({args.quarantine.as_posix()})"
    )


if __name__ == "__main__":
    main()
