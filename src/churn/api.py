"""The churn prediction service.

uv run uvicorn churn.api:app --reload                        (development)
MODEL_PATH=models/champion/model.joblib uvicorn churn.api:app --port 8000
docker build -t churn-api . && docker run --rm -p 8000:8000 churn-api   (Lab 3.2)

Endpoints:
    GET  /health   liveness: the process answers (no model call)
    GET  /model    which model version is served, with its metadata
    POST /predict  churn probabilities for 1 to 1000 customers
    GET  /metrics  Prometheus metrics (Day 4 dashboards)

Environment variables:
    MODEL_PATH         the model to serve (default models/model.joblib)
    PREDICTION_LOG     JSON-lines file of every prediction (input of the Day 4 drift report)
    SHADOW_MODEL_PATH  a second model scored in the background, NEVER returned to clients
    CHURN_API_KEY      if set, /predict requires the header X-API-Key

Every response carries an X-Request-ID header, and one JSON access-log line is written
per request.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.security import APIKeyHeader
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from churn.features import FEATURES

logger = logging.getLogger("churn.api")  # errors
access_logger = logging.getLogger("churn.access")  # one JSON line per request
if not access_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    access_logger.addHandler(_handler)
    access_logger.setLevel(logging.INFO)
    access_logger.propagate = False


# ---------- the contract of the API (validated by pydantic BEFORE the model runs) ----------


class Customer(BaseModel):
    # extra="forbid": a typo such as "tenure_month" is an error, not a silently ignored field.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "customer_id": "C042-000123",
                    "tenure_months": 5,
                    "monthly_charges": 89.9,
                    "total_charges": 449.5,
                    "contract": "month-to-month",
                    "payment_method": "electronic-check",
                    "internet_service": "fiber",
                    "support_calls": 4,
                    "is_senior": 0,
                }
            ]
        },
    )

    customer_id: str | None = None  # echoed back, never used by the model
    tenure_months: int = Field(ge=0, le=72)
    monthly_charges: float = Field(gt=0, le=500)
    total_charges: float | None = Field(default=None, ge=0)  # null for new customers
    contract: Literal["month-to-month", "one-year", "two-year"]
    payment_method: Literal["card", "bank-transfer", "electronic-check"]
    internet_service: Literal["fiber", "dsl", "none"]
    support_calls: int = Field(ge=0, le=100)
    is_senior: Literal[0, 1]


class PredictRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    customer_id: str | None
    churn_probability: float
    churn: bool


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


# ---------- metrics (a private registry per app, so tests do not share counters) ----------


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "churn_api_requests_total", "HTTP requests", ["endpoint", "status"], registry=r
        )
        self.latency = Histogram(
            "churn_api_request_latency_seconds", "Request latency", ["endpoint"], registry=r
        )
        self.predictions = Counter(
            "churn_predictions_total", "Predictions by label", ["label"], registry=r
        )
        for label in ("churn", "stay"):
            self.predictions.labels(label=label)  # exported at 0 before the first prediction
        self.probability = Histogram(
            "churn_prediction_probability",
            "Predicted churn probability",
            buckets=[i / 10 for i in range(1, 11)],
            registry=r,
        )
        self.monthly_charges = Histogram(
            "churn_input_monthly_charges",
            "Input monthly charges (a cheap drift signal)",
            buckets=[20, 40, 60, 80, 100, 120, 140],
            registry=r,
        )
        self.model_info = Gauge("churn_model_info", "Served model", ["version"], registry=r)
        self.shadow_disagreements = Counter(
            "churn_shadow_disagreements_total", "Shadow decision differs", registry=r
        )
        self.shadow_abs_diff = Histogram(
            "churn_shadow_abs_diff",
            "Absolute probability difference with the shadow model",
            buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
            registry=r,
        )
        self.shadow_errors = Counter("churn_shadow_errors_total", "Shadow failures", registry=r)


def _append_log(
    path: Path,
    rows: list[dict[str, Any]],
    proba: Any,
    version: str,
    shadow: Any = None,
) -> None:
    """Append one JSON line per prediction. A logging problem never fails a request."""
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            for i, row in enumerate(rows):
                record = {
                    "timestamp": timestamp,
                    "model_version": version,
                    **row,
                    "churn_probability": round(float(proba[i]), 4),
                }
                if shadow is not None:
                    record["shadow_probability"] = round(float(shadow[i]), 4)
                f.write(json.dumps(record) + "\n")
    except OSError:
        logger.warning("could not write the prediction log %s", path)


def create_app(
    model_path: str | Path | None = None,
    prediction_log: str | Path | None = None,
    threshold: float = 0.5,
    shadow_model_path: str | Path | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Build the app. Arguments override the environment variables (handy in tests)."""
    model_path = Path(model_path or os.environ.get("MODEL_PATH", "models/model.joblib"))
    log_value = prediction_log or os.environ.get("PREDICTION_LOG")
    log_path = Path(log_value) if log_value else None
    shadow_value = shadow_model_path or os.environ.get("SHADOW_MODEL_PATH")
    shadow_path = Path(shadow_value) if shadow_value else None
    expected_key = api_key or os.environ.get("CHURN_API_KEY")
    metrics = Metrics()

    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_api_key(key: str | None = Security(api_key_header)) -> None:
        if expected_key is None:
            return  # no key configured: open API (local development)
        # compare_digest takes the same time whatever the input: no timing attack.
        if key is None or not secrets.compare_digest(key, expected_key):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs ONCE at startup: the model is loaded before the first request, not per request.
        app.state.model = joblib.load(model_path)
        meta_file = model_path.with_name("metadata.json")
        app.state.metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        meta = app.state.metadata
        app.state.version = str(meta.get("version") or meta.get("run_id") or "unknown")
        metrics.model_info.labels(version=app.state.version).set(1)
        app.state.shadow = joblib.load(shadow_path) if shadow_path else None
        yield

    app = FastAPI(title="Churn prediction API", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start
        response.headers["X-Request-ID"] = request_id
        path = request.url.path
        if path != "/metrics":  # do not measure the scraper itself
            metrics.latency.labels(endpoint=path).observe(duration)
            metrics.requests.labels(endpoint=path, status=str(response.status_code)).inc()
        access_logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": path,
                    "status": response.status_code,
                    "duration_ms": round(duration * 1000, 1),
                }
            )
        )
        return response

    def _shadow_scores(X: pd.DataFrame, proba: Any) -> Any:
        """Score the shadow model; any failure is counted and logged, never raised."""
        if app.state.shadow is None:
            return None
        try:
            shadow = app.state.shadow.predict_proba(X)[:, 1]
        except Exception:
            metrics.shadow_errors.inc()
            logger.exception("shadow model failed")
            return None
        for p, s in zip(proba, shadow, strict=True):
            metrics.shadow_abs_diff.observe(abs(p - s))
            if (p >= threshold) != (s >= threshold):
                metrics.shadow_disagreements.inc()
        return shadow

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model")
    def model_info() -> dict[str, Any]:
        return {"version": app.state.version, **app.state.metadata}

    # A plain `def` (not async): FastAPI runs it in a thread pool, so the CPU-heavy model
    # call does not block the server's event loop.
    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
    def predict(request: PredictRequest) -> PredictResponse:
        rows = [c.model_dump() for c in request.customers]
        X = pd.DataFrame(rows)[FEATURES]  # the same columns, in the same order, as training
        try:
            proba = app.state.model.predict_proba(X)[:, 1]
        except Exception as err:
            logger.exception("model inference failed")
            # The client gets no internal details (they could leak information).
            raise HTTPException(status_code=500, detail="model inference failed") from err

        predictions = []
        for row, p in zip(rows, proba, strict=True):
            label = bool(p >= threshold)
            metrics.predictions.labels(label="churn" if label else "stay").inc()
            metrics.probability.observe(p)
            metrics.monthly_charges.observe(row["monthly_charges"])
            predictions.append(
                Prediction(
                    customer_id=row["customer_id"],
                    churn_probability=round(float(p), 4),
                    churn=label,
                )
            )

        shadow = _shadow_scores(X, proba)  # metrics and log only: never in the response
        if log_path is not None:
            _append_log(log_path, rows, proba, app.state.version, shadow)
        return PredictResponse(model_version=app.state.version, predictions=predictions)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()  # the object uvicorn serves: churn.api:app
