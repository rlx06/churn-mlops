# Production readiness review: churn-classifier v3

**Verdict: ready for a supervised canary, not yet for unattended production.** The
engineering basics are in place with evidence; the gaps are in operations (nobody is
paged by an alert), automated drift checks (no shared data or registry for CI), and the
fairness review of v3.

Reviewed 2026-12-15 on `main` after Lab 4.4. "Partial" = in place but with a named gap.

| Area | Question | Status | Evidence |
| --- | --- | --- | --- |
| Reproducibility | Can anyone rebuild the same model from the repo? | Yes | `uv.lock` (exact packages), `params.yaml` (every number, seed 42), `dvc.yaml` + `dvc.lock` (pipeline and hashes); CI rebuilds data-v2 and checks its MD5 before `dvc repro` (`.github/workflows/ci.yml`) |
| Data | Is the training data versioned and checked? | Yes | DVC tags `data-v1`, `data-v2` (`data/raw/customers.csv.dvc`); contract `src/churn/schema.py` (fails in `prepare`, quarantines at scoring time); `tests/test_data.py` |
| Quality | Is a bad model blocked before release? | Yes | Quality gate `min_roc_auc: 0.75` in `src/churn/evaluate.py` (job `train` goes red, PR #2 test); 66 tests in CI (`quality` job); ruleset `protect-main` requires `quality` and `train` |
| Lineage | Can we trace a served model to its data, code and run? | Yes | MLflow run per training with `git_commit` tag; registry versions v1-v3 with aliases; `/model` endpoint returns the served version and run id; `models/metadata.json` |
| Delivery | Can we ship and roll back safely? | Yes | Non-root image (`Dockerfile`), published to ghcr.io by CI; rollback v3 -> v2 rehearsed in about 95 s (Lab 4.3); shadow mode and canary router with automatic rollback (`src/churn/router.py`, `tests/test_router.py`); zero-failure rolling updates on Kubernetes (`loadtest/REPORT.md`) |
| Operations | Will someone know when it breaks, and what to do? | Partial | Prometheus alerts `ApiDown`, `HighLatencyP95` (`monitoring/alerts.yml`), Grafana dashboard; capacity measured (about 20-25 req/s per container, `loadtest/REPORT.md`). **Gap:** no Alertmanager routing or on-call, no runbook link in the alert annotations |
| Drift | Will we see the data or the model change? | Partial | `ChurnRateShift` alert (fired in Lab 4.1); `src/churn/monitoring.py` (PSI, domain classifier, real ROC AUC), results in `monitoring/DRIFT.md`. **Gap:** `.github/workflows/drift-check.yml` cannot run: no shared DVC remote, registry or production data for CI |
| Documentation | Is the model described for its users? | Partial | `MODEL_CARD.md` (v3: data, metrics, limits, rollback). **Gap:** the slice and calibration analysis was done for v2, not redone for v3 |
| Responsibility | Are people protected from unfair or automatic decisions? | Partial | A person always decides whether to call (`MODEL_CARD.md`); slice and equal-opportunity tests on `is_senior` (`tests/test_model.py`); AI Act assessment (`AI_ACT.md`). **Gap:** no data protection impact assessment (DPIA) and no recorded legal review; no process yet for customers who object to profiling |

## Before unattended production

1. Route alerts to an on-call person, with a runbook link in each alert (`monitoring/alerts.yml`).
2. Move DVC data and the MLflow registry to shared storage so `drift-check.yml` can run weekly.
3. Redo the slice, calibration and senior/non-senior analysis for v3 and update `MODEL_CARD.md`.
4. Legal review of `AI_ACT.md`, a DPIA, and a way to honour objections to profiling.
