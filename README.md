# churn-mlops

Predicts which customers of a telecom operator will cancel next month.
It started as a notebook (`notebooks/churn_notebook.ipynb`) and is being turned into a
reproducible, tested, versioned production system (aivancity MLOps course).

## Quick start

Needs [uv](https://docs.astral.sh/uv/), git and make.

```bash
make install   # create .venv with the exact versions of uv.lock
make data      # generate data/raw/customers.csv (seed 42)
make train     # prepare the data, train, print ROC AUC and accuracy
```

Running `make train` twice, on any machine, prints the same metrics.

## Layout

| Path | Role |
|---|---|
| `params.yaml` | every parameter that changes a result (seed, split, model) |
| `src/churn/data.py` | synthetic CRM export generator |
| `src/churn/config.py` | loads `params.yaml` |
| `src/churn/features.py` | feature lists and the scikit-learn Pipeline |
| `src/churn/prepare.py` | remove duplicates, stratified train/test split |
| `src/churn/train.py` | train, evaluate, save `models/model.joblib` |
