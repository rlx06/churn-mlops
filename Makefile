# Shortcuts for the commands of the project. Run `make help` to list them.
# Recipe lines MUST start with a TAB character, not spaces.

.PHONY: help install data train

help:  ## list the commands
	@echo make install  - create .venv with the exact versions of uv.lock
	@echo make data     - generate the raw customer export, seed 42
	@echo make train    - clean and split the data, then train and evaluate the model

install:  ## exact versions from uv.lock
	uv sync

data:  ## same seed, same file, on every machine
	uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv

train:  ## prepare, then train
	uv run python -m churn.prepare
	uv run python -m churn.train
