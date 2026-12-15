# Drift report: three simulated weeks (Lab 4.2)

**The price increase is caught by every signal, the normal week by none, and the
intermediate week is the instructive one: performance has already dropped while only one
feature crosses the PSI threshold.**

Reference: `data/processed/train.csv` (4 000 rows). Model: champion v2 (offline ROC AUC 0.8571).
Each week: 600 customers from `churn.simulate`, then

```
uv run python -m churn.monitoring --current data/production/labeled_<seed>.csv \
    --model models/champion/model.joblib --multivariate --estimate --out reports/drift-week<seed>.json
```

The JSON reports are in `reports/` (git-ignored: regenerate them with the commands above).

## Results

| Signal | Week 7, normal (`--drift 0.0`) | Week 9, halfway (`--drift 0.6`) | Week 8, price rise (`--drift 1.0`) |
| --- | --- | --- | --- |
| PSI `monthly_charges` | 0.026 | **0.230** | **0.372** |
| PSI `support_calls` | 0.006 | 0.070 | **0.433** |
| PSI `contract` | 0.004 | 0.029 | 0.157 |
| Features drifted (PSI > 0.2) | 0 of 7 | 1 of 7 (14 %) | 2 of 7 (29 %) |
| Dataset drift (>= 25 %) | no | **no** | yes |
| Domain classifier AUC (> 0.6 = drift) | 0.483 | **0.689** | 0.821 |
| ROC AUC on the labeled week | 0.846 | **0.770** | 0.796 |
| Degraded (drop > 0.05) | no | yes | yes |
| Estimated precision (no labels) | 0.659 | 0.711 | 0.731 |
| Real precision | 0.661 | 0.550 | 0.485 |
| Estimated churn rate | 27.8 % | 37.5 % | 45.0 % |
| Real churn rate | 28.7 % | 30.3 % | 27.8 % |
| **Recommendation** | no action | **retrain** | **retrain** |

## What each signal saw

- **PSI per feature.** It sees the bills about 14 EUR higher (`monthly_charges` 60.8 -> 74.9 on
  week 8) and the extra support calls. `contract` moved too (PSI 0.157: more monthly contracts)
  but stays below 0.2: worth watching, not an alert. The p-values are ~0 for almost every
  change: with hundreds of rows any difference is "significant", so the decision uses the PSI.
- **Dataset drift rule (25 % of features).** It flags week 8, but **misses week 9**: only one
  feature out of seven crossed 0.2.
- **Domain classifier.** It catches week 9 (AUC 0.689), because it looks at all features
  *together*: a slightly higher bill plus a slightly different spend per month plus slightly
  more calls per year is enough to tell this week from the training data. Its top features
  (`monthly_charges`, `avg_monthly_spend`, `calls_per_year`) say where to look.
- **Real performance.** The only proof that the model is worse, and it arrives late (labels
  come weeks after the predictions). Week 9 already lost 0.087 of ROC AUC: more than week 8,
  so the damage does not grow in step with the PSI.
- **Estimate without labels.** Excellent on the normal week (0.659 vs 0.661), but far too
  optimistic after the change: it predicts 45 % churners on week 8 when 27.8 % really
  leave. The model's probabilities are no longer calibrated (concept drift: price now matters
  more, support calls no longer signal churn). A gap between estimate and reality, once the
  labels arrive, is itself a drift signal.

## Why week 9 degrades before most features cross the PSI threshold

The simulated change is not only a shift of the inputs (data drift) but also a change of the
relationship between the inputs and churn (concept drift). Even a moderate input shift
puts the model's mistakes in the wrong place, and the real churn rate barely moved
(28.7 % -> 30.3 %) while the predicted churn rate jumped to 31.8 %. Feature-by-feature PSI
measures *how different the inputs look*, not *how wrong the model is*. Hence: monitor the
inputs (cheap, immediate), add a multivariate check, and confirm with real performance as
soon as labels arrive.
