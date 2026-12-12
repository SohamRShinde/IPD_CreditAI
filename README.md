# CreditAI

**Graph-augmented credit scoring with calibrated ensembles and explainable decisions.**

CreditAI is a full-stack implementation of the IPD-II project and the accompanying ICCUBEA paper. An applicant
fills in a loan application; the platform pulls bureau scores, links the applicant to other applications that
share a device, phone or address, estimates a calibrated 12-month probability of default, prices the loan,
and explains the decision. Underwriters and risk teams work from an admin console that exposes every stage of
the ML pipeline: WoE bins, scorecard points, Optuna trials, GraphSAGE training, calibration, SHAP, fairness and drift.

```
apps/web        React 18 + TypeScript + Vite   customer journey + underwriting console
services/api    FastAPI gateway                auth (JWT/RBAC), applications, reviews, audit, monitoring
services/ml     ML package + FastAPI service   8-stage pipeline, model registry, real-time scoring
```

## Results (held-out test set, 12,000 applicants)

| Model | AUC-ROC (95% CI) | Gini | KS | Brier |
|---|---|---|---|---|
| WoE + logistic regression scorecard | 0.784 (0.767–0.799) | 0.568 | 0.442 | 0.0692 |
| XGBoost + LightGBM, tabular only | 0.787 (0.770–0.802) | 0.574 | 0.445 | 0.0684 |
| Ensemble + GraphSAGE embeddings | 0.804 (0.790–0.816) | 0.608 | 0.474 | 0.0672 |
| **Ensemble + GraphSAGE + isotonic (production)** | **0.800 (0.787–0.812)** | **0.600** | **0.466** | **0.0673** |
| Ensemble + PCA fallback (the paper's reported setup) | 0.781 | 0.562 | 0.437 | 0.0691 |

* **Graph lift:** ΔAUC +0.0171, paired-bootstrap 95% CI +0.0103 to +0.0232. With the PCA fallback the lift is
  −0.0007 (CI −0.0035 to +0.0019): PCA carries no relational signal, which is the limitation the paper reports.
* **Where it comes from:** for applicants who share an identifier with someone else, AUC rises from 0.742 to 0.819 and
  the share of eventual defaulters that would be auto-approved falls from 41.6% to 17.3%. For planted fraud-ring
  members the mean predicted PD moves from 6.7% to 34.0% (observed 34.9%). Isolated applicants see no change.
* **Scorecard vs ensemble:** without graph features the two are statistically indistinguishable, matching the paper
  and Lessmann et al. (2015).
* **Fairness:** gender passes (DIR 0.987). Age band is flagged (DIR 0.39): younger applicants have thinner bureau
  files and default more. The console explains the flag and the options; it is not hidden.

> **Data caveat.** The public Home Credit tables have no applicant-to-applicant links, so the pipeline trains on a
> synthetic 60,000-row dataset in the Home Credit schema with planted households and fraud rings
> (`services/ml/creditai_ml/data/synthetic.py`). The graph results show the method works when relational signal
> exists; they are not evidence about any real lender's portfolio. The credit bureau is a deterministic mock.

## Quick start

Requires Python 3.11+ (via [uv](https://docs.astral.sh/uv/)), Node 20+.

```bash
make setup            # .venv with Python 3.12, ML + API packages, torch (CPU), web deps
make train            # generate data and run the 8-stage pipeline (~80 s, 40 Optuna trials per model)
make dev              # ML service :8001, API :8000, web :5173 (seeds the database on first run)
```

Open <http://localhost:5173> for the customer site and <http://localhost:5173/admin> for the console.
Seeded staff accounts (development only, password = `SEED_PASSWORD`, default `creditai-dev`):

| Account | Role | Can |
|---|---|---|
| `admin@creditai.local` | admin | everything, including promoting models |
| `underwriter@creditai.local` | underwriter | review applications, decision lab |
| `risk@creditai.local` | risk_analyst | models, retraining, monitoring, audit (no reviews) |

Other targets: `make test` (pytest + vitest + tsc), `make lint`, `make train-pca` (reproduce the paper's run),
`make seed`, `make build`. Full stack in containers: `cp .env.example .env && docker compose up --build`.

## What the console shows

| Page | What it is for |
|---|---|
| Overview | volumes, approval mix, mean PD, expected loss, review backlog, latency |
| Applications | queue, filters, full decision trace per applicant: SHAP waterfall, reason codes, policy rules, graph neighbourhood, scorecard challenger, model input, underwriter override with audit |
| Decision lab | what-if scoring against the live model, including attaching an applicant to a known fraud-ring device |
| Model registry | runs, promotion, **retrain from the UI** with live per-stage progress |
| Model report | pipeline stages & logs, test metrics with CIs, ROC/KS, segment analysis, calibration, WoE/IV and scorecard points, SHAP importance, graph stats & GNN training curve, Optuna trials, risk grades, fairness, config |
| Graph explorer | two-hop neighbourhood of any applicant |
| Monitoring | live PSI vs training reference, approval-rate drift, override rate |
| Fairness | DIR / DPD / equal-opportunity gap on the test set and on live decisions |
| Audit log, System | append-only trail; live service health, architecture, endpoint catalogue |

## Documentation

* [docs/architecture.md](docs/architecture.md): services, data flow, security model
* [docs/ml-pipeline.md](docs/ml-pipeline.md): the eight stages, leakage controls, evaluation protocol
* [docs/api.md](docs/api.md): endpoint reference
* [docs/adr/](docs/adr): design decisions and the reasons for them

Interactive OpenAPI docs: <http://localhost:8000/docs> (gateway) and <http://localhost:8001/docs> (ML service).

## Team

Soham Shinde, Bhavya Sutaria, Raj Panchali, Kush Viradiya. Guide: Prof. Sindhu Nair.
Department of Computer Engineering, Dwarkadas J. Sanghvi College of Engineering, 2026–27.

CreditAI is an academic decision-support prototype, not a production lending system.
