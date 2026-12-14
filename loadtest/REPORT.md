# Load test report: one API container (Lab 3.4, Step 1)

**Saturation point: about 20 to 25 requests per second for one container with 1 CPU.**
Past about 10 concurrent users, throughput stops growing and only the waiting time grows.

## Set-up

| Item | Value |
| --- | --- |
| Image | `churn-api` (Lab 3.2 Dockerfile), champion model v2, one uvicorn process |
| Limits | `docker run --cpus 1 --memory 768m`: the same limits as `k8s/deployment.yaml` |
| Load | `loadtest/locustfile.py`: batches of 1 to 20 customers to `POST /predict`, think time 0.1 to 0.5 s, `GET /health` 1 time in 11 |
| Machine | Laptop, Windows 11, Docker Desktop VM with 4 CPUs and 6 GB (shared with other containers) |
| Run | 20 s per level, Locust 2.48, `make loadtest USERS=<users>` (with `-t 20s` per level) |

Unloaded, one request takes about 13 ms for `/health` and 35 to 65 ms for `/predict`
(pydantic validation, a pandas DataFrame and the model, for about 10 customers).

## Results (1 CPU)

| Users | req/s | p50 (ms) | p95 (ms) | p99 (ms) | Failures |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 13.2 | 46 | 340 | 380 | 0 |
| 10 | 20.4 | 92 | 410 | 560 | 0 |
| 20 | 22.2 | 400 | 2400 | 2900 | 0 |
| 40 | 25.5 | 1100 | 2200 | 2400 | 0 |
| 80 | 26.4 | 2400 | 3400 | 3600 | 0 |

The standard run of the lab (30 users, 1 minute) gave 28.5 req/s, p50 670 ms and p95 1300 ms,
with 0 failures: already past the knee.

For comparison, **without** the CPU limit: 10 users gave 23.2 req/s (p95 310 ms), and 40 users
gave 34.5 req/s (p95 1200 ms).

## Reading the results

- **The knee is at about 10 users and 20 req/s.** Below it, adding users adds throughput.
  Above it, throughput is flat at about 25 req/s while p50 goes from 92 ms to 2.4 s:
  requests wait in a queue for the one CPU.
- **Little's law** says throughput X = N / (Z + R), with N users, think time Z (0.3 s on
  average) and response time R. With 5 users: 5 / (0.3 + 0.08) = 13 req/s, which matches.
  With 80 users the formula would need 260 req/s, but the CPU gives only about 26, so R grows
  until 80 / (0.3 + R) = 26, which means R is about 2.8 s. That is what we see.
- **No failures, only slowness.** The API never returns errors under overload. It becomes slow,
  which is worse to detect: a p95 target and an alert on it are needed (Day 4).
- **Why not more without the limit?** One uvicorn process runs Python on about one core
  (the GIL), so removing the Docker limit only gives about +35%. The course's reference
  reached about 100 req/s on a 16-core laptop with a lighter request. Our numbers are lower
  because the Docker VM has 4 CPUs shared with other containers, and each `/predict` costs
  about 40 ms of CPU.

## Decision

- Keep one container under **about 20 req/s** for a p95 below 500 ms.
- More throughput means **more containers** (Kubernetes replicas and an HPA, Steps 3 to 5),
  or more uvicorn workers per container. A faster CPU alone is not enough.
- Always load-test the **production image with production limits**, not `make serve` with `--reload`.
