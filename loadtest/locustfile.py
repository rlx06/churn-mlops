"""Load test of the prediction API (Lab 3.4, Step 1).

Each simulated user sends a batch of 1 to 20 random customers to POST /predict,
waits 0.1 to 0.5 s, and sometimes checks GET /health (weights 10 to 1).

The customers respect the API contract (src/churn/api.py): an invalid row would
give a 422, and we would measure the validation errors instead of the model.

Run (API on port 8000 first, e.g. `make run-image`):
    uvx locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 30 -r 10 -t 1m --only-summary
"""

import random

from locust import HttpUser, between, task

CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENTS = ["card", "bank-transfer", "electronic-check"]
INTERNET = ["fiber", "dsl", "none"]


def random_customer() -> dict:
    tenure = random.randint(0, 72)
    monthly = round(random.uniform(20, 120), 2)
    return {
        "tenure_months": tenure,
        "monthly_charges": monthly,
        # a new customer (tenure 0) has no total yet: null, as in the real export
        "total_charges": round(tenure * monthly, 2) if tenure > 0 else None,
        "contract": random.choice(CONTRACTS),
        "payment_method": random.choice(PAYMENTS),
        "internet_service": random.choice(INTERNET),
        "support_calls": random.randint(0, 8),
        "is_senior": random.randint(0, 1),
    }


class ApiUser(HttpUser):
    # "think time" Z between two requests of one user (Little's law: X = N / (Z + R))
    wait_time = between(0.1, 0.5)

    @task(10)
    def predict(self) -> None:
        batch = [random_customer() for _ in range(random.randint(1, 20))]
        self.client.post("/predict", json={"customers": batch})

    @task(1)
    def health(self) -> None:
        self.client.get("/health")
