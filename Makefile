# Shortcuts for the commands of the project. Run `make help` to list them.
# Recipe lines MUST start with a TAB character, not spaces.

.PHONY: help install data pipeline mlflow-ui tune register promote export serve batch image run-image audit lint format test

help:  ## list the commands
	@echo make install  - create .venv with the exact versions of uv.lock, install git hooks
	@echo make data     - generate the raw customer export, seed 42
	@echo make pipeline - run the DVC pipeline: prepare, train, evaluate, only what changed
	@echo make mlflow-ui - open the MLflow UI on http://localhost:5000
	@echo make tune     - hyperparameter search with Optuna, 20 trials, results in reports/
	@echo make register - register the last trained model as @challenger
	@echo make promote  - promote @challenger to @champion if it is better
	@echo make export   - export @champion to models/champion for serving
	@echo make serve    - run the prediction API on http://localhost:8000/docs
	@echo make batch    - score data/production/week.csv into reports/scores.csv
	@echo make image    - build the Docker image churn-api, needs models/champion: make export
	@echo make run-image - run the image on http://localhost:8000/docs
	@echo make audit    - look for known vulnerabilities in the packages of the image
	@echo make lint     - check the code style without changing anything
	@echo make format   - fix the code style
	@echo make test     - run the test suite

install:  ## exact versions from uv.lock; --extra train adds DVC (plain uv sync removes it)
	uv sync --extra train
	uv run pre-commit install

data:  ## same seed, same file, on every machine
	uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv

pipeline:  ## Run the DVC pipeline: prepare, train and evaluate
	uv run dvc repro
	uv run dvc metrics show

mlflow-ui:  ## Open the MLflow UI on http://localhost:5000 (Ctrl+C to stop)
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

tune:  ## Hyperparameter search with Optuna (20 trials)
	uv run python -m churn.tune --trials 20

# The life of a model: register (challenger) -> promote (champion) -> export (serving).
register:  ## Register the last trained model as @challenger
	uv run python -m churn.registry register

promote:  ## Promote @challenger to @champion if it is better
	uv run python -m churn.registry promote

export:  ## Export @champion to models/champion for the serving image
	uv run python -m churn.registry export --alias champion --out models/champion

# On Windows make runs recipes with cmd.exe: `VAR=x cmd` does not work there, so the
# variables are exported for this target only (works on every OS).
serve: export MODEL_PATH = models/champion/model.joblib
serve: export PREDICTION_LOG = logs/predictions.jsonl
serve:  ## Run the prediction API (Ctrl+C to stop), docs on http://localhost:8000/docs
	uv run uvicorn churn.api:app --reload --port 8000

batch:  ## Score the weekly export: sorted call list + quarantined rows
	uv run python -m churn.batch --input data/production/week.csv --output reports/scores.csv

# The image serves models/champion/: run `make export` first.
image:  ## Build the Docker image (multi-stage, non-root, cached)
	docker build -t churn-api .

run-image:  ## Run the image (Ctrl+C to stop)
	docker run --rm -p 8000:8000 --name churn-api churn-api

# Audits exactly what is in the image: uv.lock without dev tools and without the train extra.
audit:  ## Known vulnerabilities (CVEs) in the runtime dependencies
	uv export --frozen --no-dev --no-emit-project -q -o reports/requirements-runtime.txt
	uvx pip-audit -r reports/requirements-runtime.txt --require-hashes --disable-pip

lint:  ## what CI will run on Day 3: no file is modified
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest
