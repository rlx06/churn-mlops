# PromQL queries (Lab 4.1, Step 4)

Run them at http://localhost:9090/query or in Grafana > Explore.
Results measured after 1 minute of normal traffic (`churn.simulate --drift 0.0`, 12 x 150 customers).

| # | Question | PromQL | Result |
| --- | --- | --- | --- |
| 1 | Requests per second on `/predict` | `sum(rate(churn_api_requests_total{endpoint="/predict"}[1m]))` | 0.29 req/s |
| 2 | p95 latency of `/predict` | `histogram_quantile(0.95, sum by (le) (rate(churn_api_request_latency_seconds_bucket{endpoint="/predict"}[5m])))` | 0.027 s |
| 3 | Share of customers predicted to churn | `sum(rate(churn_predictions_total{label="churn"}[5m])) / sum(rate(churn_predictions_total[5m]))` | 0.205 |
| 4 | Invalid requests (422) in the last hour | `sum(increase(churn_api_requests_total{endpoint="/predict", status="422"}[1h]))` | 4.5 for 4 sent |

Notes:

- `rate()` is per second, averaged over the window `[1m]`. Use it on counters (`_total`), never on gauges.
- `histogram_quantile` needs `sum by (le)`: it rebuilds one histogram from the buckets of every series.
- `increase()` extrapolates to the edges of the window, so 4 errors can show as 4.5. It is an estimate, not an exact count.
- Prometheus scrapes every 5 s: a burst shorter than that can be missed by `rate()` over a short window.

## Recording rules (Step 6)

`monitoring/alerts.yml` also stores queries 2 and 3 as new metrics, computed every 5 s:

| Recorded metric | Same as | Checked value |
| --- | --- | --- |
| `churn:predicted_churn_share:rate5m` | query 3 | 0.187 (query 3 gave 0.189 a few seconds later) |
| `churn:predict_latency_p95:rate5m` | query 2 | 0.041 s |

## Alerts observed (Step 5)

- **ChurnRateShift**: with drifted traffic (`--drift 1.0`, 24 x 300 customers every 10 s), the churn
  share rose from 0.205 to 0.35 in about 3 min: *pending* at 2 min 58 s, *firing* 1 min later
  (share 0.405). The model predicted about 45 % churners while the true churn rate of those
  customers was about 32 %: the alert is a symptom, not a proof that customers really leave more.
- **ApiDown**: `docker compose stop api` -> *pending* after 5 s, *firing* after 33 s (`for: 30s`).
