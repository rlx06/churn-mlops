# syntax=docker/dockerfile:1
#
# The churn prediction API as a container image.
#
#   docker build -t churn-api .
#   docker run --rm -p 8000:8000 churn-api        -> http://localhost:8000/docs
#
# Two stages ("multi-stage build"):
#   1. builder  has uv and builds the virtual environment (the libraries) from uv.lock;
#   2. runtime  gets ONLY that environment, the champion model and our code.
# uv, its download cache and the build tools stay in stage 1: the final image is smaller
# and has fewer programs an attacker could use.

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- stage 1: builder
FROM python:${PYTHON_VERSION}-slim AS builder

# uv as a single binary, pinned: the same version on every build.
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

# UV_COMPILE_BYTECODE: write the .pyc files now, so the container starts faster.
# UV_LINK_MODE=copy: the cache is a separate mount, so files are copied, not linked.
# UV_PYTHON_DOWNLOADS=never: use the Python of the base image, never download another.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# LAYER CACHING: copy the dependency files first, and install the dependencies alone.
# Docker re-uses this (slow) layer as long as pyproject.toml and uv.lock do not change:
# editing a .py file later only rebuilds the (fast) layers below.
# CACHE MOUNT: /root/.cache/uv survives between builds but is NOT in the image, so even
# when the lock changes, the packages already downloaded are not downloaded again.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
# --frozen: install exactly uv.lock, fail if it is out of date (never re-resolve)
# --no-dev: no pytest, ruff... ; no --extra train: no DVC, MLflow, Optuna, SHAP
# --no-install-project: only the libraries. Our own code is NOT put in .venv: if it were,
# every code change would make a new 500 MB .venv layer to copy and store again.

# ---------------------------------------------------------------- stage 2: runtime
FROM python:${PYTHON_VERSION}-slim AS runtime

# A user without privileges: if someone breaks into the API, they are not root.
RUN groupadd --system app && useradd --system --gid app --no-create-home app

WORKDIR /app
# From the least to the most often changed: libraries, then model, then code.
# No --chown: the files belong to root and are read-only for "app", so even a hacked API
# cannot modify its own code or model.
COPY --from=builder /app/.venv /app/.venv
# Which model goes in the image: models/champion locally (make export), models in CI (the
# model the train job just trained and gated): docker build --build-arg MODEL_DIR=models .
ARG MODEL_DIR=models/champion
COPY ${MODEL_DIR}/model.joblib ${MODEL_DIR}/metadata.json ./models/serving/
COPY src ./src

# PATH: "python" and "uvicorn" are the ones of the venv.
# PYTHONPATH: Python finds the churn package in /app/src (it is not installed in .venv).
# PYTHONUNBUFFERED: logs appear at once in `docker logs`, not in blocks.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/serving/model.joblib

USER app
EXPOSE 8000

# Docker (and later the orchestrator) asks /health every 30 s; 3 failures = unhealthy.
# Python is used because curl is not installed in the slim image (fewer tools = safer).
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

# Exec form (a JSON list): uvicorn is process 1 and receives Ctrl+C / `docker stop`.
# --host 0.0.0.0: listen on the container's network, not only inside it.
CMD ["uvicorn", "churn.api:app", "--host", "0.0.0.0", "--port", "8000"]
