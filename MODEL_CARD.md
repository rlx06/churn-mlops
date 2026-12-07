# Model card: churn-classifier v2

## Model details

- **Type:** logistic regression (C = 1.0) in a scikit-learn pipeline: ratio features
  (`avg_monthly_spend`, `calls_per_year`), scaling, one-hot encoding.
- **Version:** `churn-classifier` v2 in the MLflow registry, alias `@champion`
  (replaces v1, a random forest).
- **Lineage:** MLflow run `cdfab1863de84544b5f08ce5c97cf6ef`, Git commit `6cf0a8c`,
  trained 2026-12-05. (The git history was rewritten before publishing, so
  `models/metadata.json` and the MLflow run still show this commit's old id, `24c174d`.)
- **Why this model:** an Optuna search (20 trials, Lab 2.3) found logistic regression
  better than random forests in cross-validation (0.8243 vs 0.8085). The tuned
  C ≈ 2.19 gained only 0.0001, which is noise, so the default C = 1.0 was kept.

## Intended use

Rank residential customers by their risk of cancelling next month, so the retention
team calls the riskiest ones first (about 300 calls per week out of 5,000 customers).
A person always decides whether to call.

## Out-of-scope uses

Pricing, credit or any automatic decision without a person; business customers;
customers in their first month (no billing history yet).

## Training data

CRM export of 5,000 customers (DVC tag `data-v1`, md5 `b71192fb…`). Duplicates are
removed and the rows are checked against the data contract (`src/churn/schema.py`).
80% (4,000 customers) is used for training. The churn rate is 27%.

## Evaluation data

The other 20% (1,000 customers), stratified on churn. These customers were never used
for training or model selection (selection used cross-validation on the training set).

## Metrics

| Metric (test set, threshold 0.5) | v2 (this model) | v1 (random forest) |
|---|---|---|
| ROC AUC | **0.857** | 0.843 |
| Precision / recall | 0.70 / 0.52 | 0.69 / 0.45 |
| Brier score | 0.132 | 0.139 |
| Expected calibration error | 0.024 | 0.041 |
| Profit with 60 calls per 1,000 customers | 4,210 € | 4,380 € |

**Statistical check:** the ROC AUC gain is +0.0143, with a paired bootstrap 95% interval
of [+0.0057, +0.0231], so the gain is real. On the metric the business uses, the
share of churners among the 60 calls, the difference (−0.033, interval
[−0.10, +0.05]) is **not** significant. The two models are equivalent for the call
list.

**Slices (ROC AUC):**

| Slice | Customers | ROC AUC |
|---|---|---|
| Seniors / others | 169 / 831 | 0.844 / 0.859 |
| Fiber / DSL / no internet | 449 / 356 / 195 | 0.822 / 0.846 / 0.847 |
| Month-to-month / one-year / two-year | 528 / 262 / 210 | 0.822 / 0.810 / 0.888 |

## Limitations

- Trained on one synthetic export (one point in time). The model will degrade if prices,
  offers or the support process change, so drift monitoring is planned for Day 4.
- Weaker on fiber customers and on one-year contracts (about 0.81 to 0.82 ROC AUC).
- Most of its mistakes are churners on one- or two-year contracts rated as safe. The
  contract end date would probably help.

## Ethical considerations

- The model uses `is_senior`. The gap between seniors and other customers is checked
  by tests (`tests/test_model.py`, slice and equal-opportunity tests). The current gap
  is 0.015 ROC AUC.
- A high score must lead to a retention call, never to a less favourable offer.
- GDPR: customer ids are pseudonymised, and reports containing ids are kept out of git.

## Owners and contact

- ML team: owns the training pipeline, the registry and this card.
- Business owner: head of retention. They validate the business parameters in
  `params.yaml`.
