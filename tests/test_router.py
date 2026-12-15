"""Tests of the canary router (Lab 4.4), with a fake network: no real backend needed."""

import httpx
import pytest
from fastapi.testclient import TestClient

from churn.router import Guardrail, bucket, create_app

CUSTOMER = {
    "tenure_months": 5,
    "monthly_charges": 89.9,
    "total_charges": 449.5,
    "contract": "month-to-month",
    "payment_method": "electronic-check",
    "internet_service": "fiber",
    "support_calls": 4,
    "is_senior": 0,
}


def backends(canary_fails: bool = False) -> httpx.MockTransport:
    """Champion on :8001 answers version 2, canary on :8002 answers version 3 (or is down)."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8002 and canary_fails:
            raise httpx.ConnectError("canary is down", request=request)
        rows = httpx.Response(200, content=request.content).json()["customers"]
        version = "3" if request.url.port == 8002 else "2"
        predictions = [
            {"customer_id": r.get("customer_id"), "churn_probability": 0.6, "churn": True}
            for r in rows
        ]
        return httpx.Response(200, json={"model_version": version, "predictions": predictions})

    return httpx.MockTransport(handler)


def customers(n: int) -> list[dict]:
    return [{**CUSTOMER, "customer_id": f"C042-{i:06d}"} for i in range(n)]


def router(percent: int, canary_fails: bool = False, **guard) -> TestClient:
    app = create_app(
        champion_url="http://champion:8001",
        canary_url="http://canary:8002",
        percent=percent,
        guardrail=Guardrail(**guard) if guard else None,
        transport=backends(canary_fails),
    )
    return TestClient(app)


def test_bucket_is_sticky_and_spreads_customers():
    rows = customers(2000)
    assert [bucket(r) for r in rows] == [bucket(r) for r in rows]  # same answer every time
    share = sum(bucket(r) < 25 for r in rows) / len(rows)
    assert 0.22 < share < 0.28


def test_a_quarter_goes_to_the_canary_and_the_order_is_kept():
    rows = customers(400)
    with router(25) as client:
        body = client.post("/predict", json={"customers": rows}).json()
    variants = [p["variant"] for p in body["predictions"]]
    assert 0.18 < variants.count("canary") / len(rows) < 0.32
    assert [p["customer_id"] for p in body["predictions"]] == [r["customer_id"] for r in rows]
    assert all(
        p["model_version"] == ("3" if p["variant"] == "canary" else "2")
        for p in body["predictions"]
    )


def test_zero_percent_sends_everyone_to_the_champion():
    with router(0) as client:
        body = client.post("/predict", json={"customers": customers(100)}).json()
    assert {p["variant"] for p in body["predictions"]} == {"champion"}


def test_a_failing_canary_is_rolled_back_without_client_errors():
    with router(50, canary_fails=True, min_calls=5, max_error_rate=0.1) as client:
        for _ in range(8):
            response = client.post("/predict", json={"customers": customers(20)})
            assert response.status_code == 200  # the champion answered instead
        state = client.get("/router").json()
        metrics = client.get("/metrics").text
    assert state["rolled_back"] is True
    assert state["percent"] == 0
    assert "churn_router_rollbacks_total 1.0" in metrics


@pytest.mark.parametrize("percent", [-1, 101])
def test_invalid_canary_percent_is_refused(percent):
    with router(0) as client:
        assert client.put("/router/canary", json={"percent": percent}).status_code == 422


def test_setting_the_canary_clears_a_rollback():
    with router(50, canary_fails=True, min_calls=5, max_error_rate=0.1) as client:
        for _ in range(6):
            client.post("/predict", json={"customers": customers(20)})
        state = client.put("/router/canary", json={"percent": 5}).json()
    assert state == {
        "percent": 5,
        "rolled_back": False,
        "reason": None,
        "canary_error_rate": 0.0,
        "canary_calls_watched": 0,
    }
