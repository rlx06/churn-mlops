"""Load from INSIDE the cluster during a rolling update (Lab 3.4, Step 4).

Why not port-forward? `kubectl port-forward` is attached to ONE pod: when the update
removes that pod, every request fails, and we would measure the tunnel, not the update.
Here we call the Service (http://churn-api), as a real client in the cluster would.

Standard library only: it runs in the API image (k8s/loadtest-pod.yaml).
Usage: python incluster.py <seconds> <threads>
Prints one line: requests ok=... failed=... by model version={...}. The goal is failed=0.
"""

import json
import random
import sys
import threading
import time
import urllib.request
from collections import Counter

URL = "http://churn-api/predict"
CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENTS = ["card", "bank-transfer", "electronic-check"]
INTERNET = ["fiber", "dsl", "none"]

ok = 0
failed = 0
versions: Counter = Counter()
errors: Counter = Counter()  # why requests failed: timeout, reset, 503...
lock = threading.Lock()


def customer() -> dict:
    tenure = random.randint(1, 72)
    monthly = round(random.uniform(20, 120), 2)
    return {
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": round(tenure * monthly, 2),
        "contract": random.choice(CONTRACTS),
        "payment_method": random.choice(PAYMENTS),
        "internet_service": random.choice(INTERNET),
        "support_calls": random.randint(0, 8),
        "is_senior": random.randint(0, 1),
    }


def worker(stop_at: float) -> None:
    global ok, failed
    while time.time() < stop_at:
        body = json.dumps({"customers": [customer() for _ in range(20)]}).encode()
        request = urllib.request.Request(
            URL, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                version = json.load(response)["model_version"]
            with lock:
                ok += 1
                versions[version] += 1
        except Exception as error:  # timeout, connection reset, 5xx: all count as a failure
            with lock:
                failed += 1
                errors[type(error).__name__ + ": " + str(error)[:60]] += 1


def main() -> None:
    seconds, threads = int(sys.argv[1]), int(sys.argv[2])
    stop_at = time.time() + seconds
    pool = [threading.Thread(target=worker, args=(stop_at,)) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    total = ok + failed
    print(
        f"requests ok={ok} failed={failed} by model version={dict(versions)} "
        f"({total / seconds:.0f} req/s)"
    )
    for reason, count in errors.most_common(5):
        print(f"  failed {count}x: {reason}")


if __name__ == "__main__":
    main()
