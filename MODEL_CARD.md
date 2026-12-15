# Model card: churn-classifier v3

## Model details

- **Type:** logistic regression (C = 1.0) in a scikit-learn pipeline: ratio features
  (`avg_monthly_spend`, `calls_per_year`), scaling, one-hot encoding. Same pipeline and
  parameters as v2: only the training data changed.
- **Version:** `churn-classifier` v3 in the MLflow registry, alias `@champion`
  (replaces v2, kept in the registry for rollback).
- **Lineage:** MLflow run `c68fd08bca7e4582af52472827ff0ad1`, trained 2026-12-15 on
  Git commit `1d6eb98` (tag `data-v2`).
- **Why a new version:** after the price increase, the drift report of the week of
  600 customers flagged `monthly_charges` (PSI 0.372) and `support_calls` (PSI 0.433),
  and v2's ROC AUC on that labeled week fell from 0.857 to 0.796 (Lab 4.2).
- **Promotion:** compared with v2 on the same 600 labeled customers of the week after
  the increase: ROC AUC 0.894 vs 0.796. Paired bootstrap: difference +0.098, 95 %
  interval [+0.062, +0.137], P(v3 better) = 1.0 (Lab 4.3).

## Intended use

Rank residential customers by their risk of cancelling next month, so the retention
team calls the riskiest ones first (about 300 calls per week out of 5,000 customers).
A person always decides whether to call.

## Out-of-scope uses

Pricing, credit or any automatic decision without a person; business customers;
customers in their first month (no billing history yet).

## Training data

CRM export of 5,000 customers **after the price increase** (DVC tag `data-v2`, md5
`91c668fe…`), generated with seed 2026 and drift 1.0. Duplicates are removed (25) and the
rows are checked against the data contract (`src/churn/schema.py`). 80% (4,000
customers) is used for training. The churn rate is 31%.

## Evaluation data

- The other 20% of `data-v2` (1,000 customers), stratified on churn, never used for
  training.
- The labeled week after the increase (`data/production/labeled_8.csv`, 600 customers),
  used for the promotion decision.
- The labeled normal week before the increase (`labeled_7.csv`, 600 customers), to see
  what happens if the old market comes back.

## Metrics

| ROC AUC | v3 (this model) | v2 (previous) |
|---|---|---|
| Test set of its own training data | **0.871** (`data-v2`) | 0.857 (`data-v1`) |
| Week after the increase (600 customers) | **0.894** | 0.796 |
| Normal week before the increase (600 customers) | 0.728 | **0.846** |

At the serving threshold 0.4, v3 on the test set: precision 0.68, recall 0.74, F1 0.71.

After deployment, the drift report of the week after the increase is clean: no feature
above PSI 0.2, ROC AUC 0.894 (offline 0.871), "no action needed".

## Limitations

- **Specialised in the new market.** v3 is much weaker on customers like those before the
  increase (0.728 vs 0.846 for v2). If the increase is cancelled, roll back to v2
  (`uv run python -m churn.registry alias champion 2`, then export and rebuild the API:
  about 1.5 minutes, rehearsed in Lab 4.3).
- Trained on one synthetic export (one point in time): monitoring (Labs 4.1 and 4.2)
  must keep running.
- The slice and calibration analysis of v2 (Lab 2.4) has not been redone for v3.

## Ethical considerations

- The model uses `is_senior`. The gap between seniors and other customers is checked
  by tests (`tests/test_model.py`, slice and equal-opportunity tests); for v3 the slice
  analysis is still to be redone.
- A high score must lead to a retention call, never to a less favourable offer.
- GDPR: customer ids are pseudonymised, and reports containing ids are kept out of git.

## Owners and contact

- ML team: owns the training pipeline, the registry and this card.
- Business owner: head of retention. They validate the business parameters in
  `params.yaml`, and decide whether the price increase is permanent (which decides
  between v3 and v2).
