"""Tests of the prediction service, in-process (no server, no network).

They use the small fixture model of conftest.py, not models/champion: the tests must run
anywhere, fast, including in CI where models/champion does not exist. They test the
SERVICE (contract, observability, safety), not the model's quality.
"""

from __future__ import annotations

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from churn.api import create_app

CUSTOMER = {
    "customer_id": "C1",
    "tenure_months": 3,
    "monthly_charges": 95.0,
    "total_charges": 285.0,
    "contract": "month-to-month",
    "payment_method": "electronic-check",
    "internet_service": "fiber",
    "support_calls": 5,
    "is_senior": 0,
}


@pytest.fixture
def client(model_file, tmp_path):
    app = create_app(model_path=model_file, prediction_log=tmp_path / "predictions.jsonl")
    with TestClient(app) as c:  # `with` runs the lifespan: the model is loaded
        yield c


# ---------- the service answers and says which model it serves ----------


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_endpoint_reports_the_version(client):
    assert client.get("/model").json()["version"] == "test"


# ---------- one answer per customer ----------


def test_predict_returns_one_probability_per_customer(client):
    second = {**CUSTOMER, "customer_id": "C2", "contract": "two-year", "tenure_months": 60}
    response = client.post("/predict", json={"customers": [CUSTOMER, second]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "test"
    assert [p["customer_id"] for p in body["predictions"]] == ["C1", "C2"]  # same order
    assert all(0 <= p["churn_probability"] <= 1 for p in body["predictions"])


def test_total_charges_is_optional(client):
    without = {k: v for k, v in CUSTOMER.items() if k != "total_charges"}
    assert client.post("/predict", json={"customers": [without]}).status_code == 200
    new_customer = {**CUSTOMER, "total_charges": None}
    assert client.post("/predict", json={"customers": [new_customer]}).status_code == 200


# ---------- the contract refuses bad input (422) before the model runs ----------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenure_months", -3),
        ("contract", "weekly"),
        ("is_senior", 5),
        ("unknown_field", 1),  # extra="forbid": typos are errors
    ],
)
def test_invalid_input_is_rejected(client, field, value):
    bad = {**CUSTOMER, field: value}
    assert client.post("/predict", json={"customers": [bad]}).status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict", json={"customers": []}).status_code == 422


# ---------- observability: metrics, prediction log, request id ----------


def test_metrics_are_exposed(client):
    client.post("/predict", json={"customers": [CUSTOMER]})
    text = client.get("/metrics").text
    assert 'churn_api_requests_total{endpoint="/predict",status="200"} 1.0' in text
    assert "churn_prediction_probability_count 1.0" in text


def test_predictions_are_logged(client, tmp_path):
    client.post("/predict", json={"customers": [CUSTOMER]})
    lines = (tmp_path / "predictions.jsonl").read_text().splitlines()
    record = json.loads(lines[-1])
    assert record["customer_id"] == "C1"
    assert "churn_probability" in record


def test_the_request_id_is_echoed_or_created(client):
    response = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"
    assert len(client.get("/health").headers["X-Request-ID"]) == 32  # uuid4 hex


# ---------- shadow mode is safe ----------


def test_shadow_model_is_scored_logged_but_never_returned(model_file, tmp_path):
    log = tmp_path / "predictions.jsonl"
    app = create_app(model_path=model_file, prediction_log=log, shadow_model_path=model_file)
    with TestClient(app) as c:
        response = c.post("/predict", json={"customers": [CUSTOMER]})
        assert "shadow" not in response.text  # clients never see the shadow model
        record = json.loads(log.read_text().splitlines()[-1])
        assert record["shadow_probability"] == record["churn_probability"]  # same model
        text = c.get("/metrics").text
        assert "churn_shadow_abs_diff_count 1.0" in text
        assert "churn_shadow_disagreements_total 0.0" in text


def test_a_failing_shadow_model_never_breaks_predictions(model_file, tmp_path):
    broken = tmp_path / "broken.joblib"
    joblib.dump("not a model", broken)
    app = create_app(model_path=model_file, shadow_model_path=broken)
    with TestClient(app) as c:
        assert c.post("/predict", json={"customers": [CUSTOMER]}).status_code == 200
        assert "churn_shadow_errors_total 1.0" in c.get("/metrics").text


# ---------- security ----------


def test_predict_requires_the_api_key_when_configured(model_file):
    app = create_app(model_path=model_file, api_key="s3cret")
    with TestClient(app) as c:
        body = {"customers": [CUSTOMER]}
        assert c.post("/predict", json=body).status_code == 401
        assert c.post("/predict", json=body, headers={"X-API-Key": "x"}).status_code == 401
        assert c.post("/predict", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200  # health stays open for the orchestrator
