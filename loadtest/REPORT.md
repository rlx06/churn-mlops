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

# Kubernetes results (Lab 3.4, Steps 2 to 5)

Local cluster: kind 0.33 (Kubernetes 1.37), one node, `kubectl apply -k k8s/`.
The load comes from `loadtest/incluster.py` in a pod (`k8s/loadtest-pod.yaml`): 12 threads,
batches of 20 customers, 240 s, through the Service `http://churn-api`.

| Test | Requests ok | Failed | Notes |
| --- | ---: | ---: | --- |
| 2 pods, no update (60 s) | 3 365 | 0 | 56 req/s |
| Rolling update champion to v3 | 12 990 | 35 | first version of the Deployment |
| Rollback (`kubectl rollout undo`) | 13 293 | 45 | 44 x "Connection refused", 1 x reset |
| Update to v3 **and** back, with `preStop: sleep 10` | 13 346 | **0** | fix kept in `k8s/deployment.yaml` |
| Autoscaling, HPA 2 to 6 pods | 16 825 | 0 | 70 req/s, 2 to 4 to 6 pods in about 70 s |

**Why the failures, and the fix.** When a pod is removed, Kubernetes sends it SIGTERM and removes
it from the Service at the same time. uvicorn closes its port at once, but for a second or two
the Service still sends it requests: "Connection refused". A `preStop` hook that waits 10 s keeps
the old pod answering until the Service has forgotten it. `maxUnavailable: 0` and the readiness
probe alone were not enough here.

**Autoscaling.** With load, CPU went well above 70 % of the 250m request, so the HPA went to 4 pods,
then 6 pods (the maximum) 15 s later. With 6 pods, CPU was still 152 % of the request: the
ceiling was reached, and the 4 CPUs of the Docker VM limit what more pods could add
(56 to 70 req/s, not x3). Next steps would be more nodes, or an alert when the HPA stays at its maximum.

**Scale-down.** The load ended at 16:41:16 and the HPA went back to 2 pods at 16:52:26
("All metrics below target"): about 11 minutes, not the 5 minutes of the default scale-down
stabilisation window. Until then the HPA kept the condition "desired count above the maximum" even
with CPU at 1 %. We did not find the exact cause; a shorter, explicit
`behavior.scaleDown.stabilizationWindowSeconds` would be the next thing to try.

**Rollback history.** After `kubectl rollout undo`, the history shows revisions 2 and 3: the undo
creates a new revision from revision 1's template, so revision 1 disappears.
Careful: `rollout undo` also brings back the *old template*. After changing the Deployment file,
go back with `kubectl set image` (or re-apply the file), not with `undo`.
