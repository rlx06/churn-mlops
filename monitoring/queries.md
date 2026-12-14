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
