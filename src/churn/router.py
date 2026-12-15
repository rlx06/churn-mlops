"""Canary router in front of two prediction APIs (Lab 4.4).

    champion (e.g. v2) on :8001, canary (e.g. v3) on :8002, the router on :8000:
    CANARY_PERCENT=25 uv run uvicorn churn.router:app --port 8000

- Sticky assignment: a customer's bucket (0-99) comes from a SHA-256 hash of their id,
  so the same customer always sees the same model, on every request and every replica.
  Customers in buckets below CANARY_PERCENT go to the canary.
- Guardrail and automatic rollback: if the canary fails too often over its last calls,
  the router sets the canary to 0 % by itself. Customers whose canary call failed are
  re-sent to the champion: the client never sees the canary's failure.
- PUT /router/canary {"percent": 5} moves the canary (and clears a rollback).
"""

import hashlib
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

logger = logging.getLogger("churn.router")


def bucket(customer: dict[str, Any]) -> int:
    """0-99, always the same for the same customer (not Python's hash(): it changes per run)."""
    key = customer.get("customer_id") or json.dumps(customer, sort_keys=True)
    return int(hashlib.sha256(str(key).encode()).hexdigest(), 16) % 100


class Guardrail:
    """Error rate of the canary over its last `window` calls; trips above `max_error_rate`.

    `min_calls` avoids rolling back on one unlucky error at the start.
    """

    def __init__(self, window: int = 50, max_error_rate: float = 0.05, min_calls: int = 20):
        self.calls: deque[bool] = deque(maxlen=window)  # True = failed
        self.max_error_rate = max_error_rate
        self.min_calls = min_calls

    def record(self, failed: bool) -> None:
        self.calls.append(failed)

    @property
    def error_rate(self) -> float:
        return sum(self.calls) / len(self.calls) if self.calls else 0.0

    def tripped(self) -> bool:
        return len(self.calls) >= self.min_calls and self.error_rate > self.max_error_rate


class CanarySetting(BaseModel):
    percent: int = Field(ge=0, le=100)


class RouterMetrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.calls = Counter(
            "churn_router_calls", "Backend calls", ["variant", "outcome"], registry=r
        )
        self.customers = Counter(
            "churn_router_customers", "Customers scored", ["variant"], registry=r
        )
        self.latency = Histogram(
            "churn_router_backend_latency_seconds", "Backend latency", ["variant"], registry=r
        )
        self.churners = Counter(
            "churn_router_predicted_churners", "Predicted churners", ["variant"], registry=r
        )
        self.percent = Gauge("churn_router_canary_percent", "Canary share in %", registry=r)
        self.rollbacks = Counter("churn_router_rollbacks", "Automatic rollbacks", registry=r)


def create_app(
    champion_url: str | None = None,
    canary_url: str | None = None,
    percent: int | None = None,
    guardrail: Guardrail | None = None,
    transport: httpx.AsyncBaseTransport | None = None,  # a fake network, for the tests
) -> FastAPI:
    urls = {
        "champion": champion_url or os.environ.get("CHAMPION_URL", "http://localhost:8001"),
        "canary": canary_url or os.environ.get("CANARY_URL", "http://localhost:8002"),
    }
    state: dict[str, Any] = {
        "percent": percent if percent is not None else int(os.environ.get("CANARY_PERCENT", 0)),
        "rolled_back": False,
        "reason": None,
        "guardrail": guardrail or Guardrail(),
    }
    metrics = RouterMetrics()
    metrics.percent.set(state["percent"])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(timeout=5.0, transport=transport) as client:
            app.state.client = client
            yield

    app = FastAPI(title="Churn canary router", lifespan=lifespan)

    async def call(variant: str, rows: list[dict], headers: dict) -> dict | None:
        """The backend's answer, or None if it is down / failing (5xx, timeout, network)."""
        start = time.perf_counter()
        try:
            response = await app.state.client.post(
                f"{urls[variant]}/predict", json={"customers": rows}, headers=headers
            )
        except httpx.HTTPError as error:
            logger.warning("%s unreachable: %s", variant, error)
            metrics.calls.labels(variant, "error").inc()
            return None
        finally:
            metrics.latency.labels(variant).observe(time.perf_counter() - start)
        if response.status_code >= 500:
            metrics.calls.labels(variant, "error").inc()
            return None
        if response.status_code >= 400:  # the client's mistake (422, 401): pass it on
            metrics.calls.labels(variant, "ok").inc()
            raise HTTPException(response.status_code, response.json().get("detail"))
        metrics.calls.labels(variant, "ok").inc()
        return response.json()

    def rollback(reason: str) -> None:
        state.update(percent=0, rolled_back=True, reason=reason)
        metrics.percent.set(0)
        metrics.rollbacks.inc()
        logger.error("canary rolled back: %s", reason)

    @app.post("/predict")
    async def predict(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
        rows = payload.get("customers")
        if not isinstance(rows, list) or not rows:
            raise HTTPException(422, "body must be {'customers': [...]} with at least one row")
        headers = {k: v for k, v in request.headers.items() if k.lower() == "x-api-key"}
        to_canary = [i for i, row in enumerate(rows) if bucket(row) < state["percent"]]
        to_champion = [i for i in range(len(rows)) if i not in set(to_canary)]
        answers: dict[int, dict] = {}

        if to_canary:
            result = await call("canary", [rows[i] for i in to_canary], headers)
            guard = state["guardrail"]
            guard.record(result is None)
            if result is None:
                to_champion = sorted(to_champion + to_canary)  # fall back: no client error
            else:
                for i, p in zip(to_canary, result["predictions"], strict=True):
                    answers[i] = {
                        **p,
                        "model_version": result["model_version"],
                        "variant": "canary",
                    }
            if guard.tripped() and not state["rolled_back"]:
                watched = len(guard.calls)
                rollback(f"canary error rate {guard.error_rate:.0%} over the last {watched} calls")

        if to_champion:
            result = await call("champion", [rows[i] for i in to_champion], headers)
            if result is None:
                raise HTTPException(502, "champion unavailable")
            for i, p in zip(to_champion, result["predictions"], strict=True):
                answers[i] = {**p, "model_version": result["model_version"], "variant": "champion"}

        predictions = [answers[i] for i in range(len(rows))]  # the client's order
        for variant in ("champion", "canary"):
            mine = [p for p in predictions if p["variant"] == variant]
            metrics.customers.labels(variant).inc(len(mine))
            metrics.churners.labels(variant).inc(sum(p["churn"] for p in mine))
        return {"predictions": predictions}

    @app.get("/router")
    def router_state() -> dict[str, Any]:
        guard = state["guardrail"]
        return {
            "percent": state["percent"],
            "rolled_back": state["rolled_back"],
            "reason": state["reason"],
            "canary_error_rate": round(guard.error_rate, 3),
            "canary_calls_watched": len(guard.calls),
        }

    @app.put("/router/canary")
    def set_canary(setting: CanarySetting) -> dict[str, Any]:
        guard = state["guardrail"]
        state.update(
            percent=setting.percent,
            rolled_back=False,
            reason=None,
            guardrail=Guardrail(guard.calls.maxlen or 50, guard.max_error_rate, guard.min_calls),
        )
        metrics.percent.set(setting.percent)
        return router_state()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
