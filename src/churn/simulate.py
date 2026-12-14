"""Simulate a week of production traffic against the running API (Lab 4.1).

    uv run python -m churn.simulate --n 150 --drift 0.0 --seed 11   # a normal week
    uv run python -m churn.simulate --n 300 --drift 1.0 --seed 101  # after a price increase

The customers come from the same generator as the training data (churn.data). The
full rows WITH the true churn label are saved to data/production/labeled_<seed>.csv:
in real life the labels arrive weeks later, and Lab 4.2 compares them with the
predictions. The API only receives customer_id and the model features.
"""

import argparse
import json
import urllib.request
from pathlib import Path

from churn.data import generate_customers
from churn.features import FEATURES


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=600, help="number of customers")
    parser.add_argument("--batch", type=int, default=50, help="customers per request")
    parser.add_argument("--drift", type=float, default=0.0, help="0 = normal, 1 = price rise")
    parser.add_argument("--seed", type=int, default=7, help="a new seed = new customers")
    args = parser.parse_args()

    customers = generate_customers(args.n, seed=args.seed, drift=args.drift, duplicates=False)
    out = Path(f"data/production/labeled_{args.seed}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    customers.to_csv(out, index=False, lineterminator="\n")

    # to_json turns NaN (a missing total_charges) into JSON null and numpy numbers into
    # plain JSON numbers: exactly what the API contract expects.
    rows = json.loads(customers[["customer_id", *FEATURES]].to_json(orient="records"))
    churners = 0
    for start in range(0, len(rows), args.batch):
        answer = post(f"{args.url}/predict", {"customers": rows[start : start + args.batch]})
        churners += sum(p["churn"] for p in answer["predictions"])

    print(
        f"sent {len(rows)} customers (drift {args.drift}): "
        f"predicted churners {churners} ({churners / len(rows):.1%}), "
        f"actual churn rate {customers['churn'].mean():.1%} -> {out}"
    )


if __name__ == "__main__":
    main()
