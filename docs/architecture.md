# Architecture

```
            ┌──────────────┐  HTTPS   ┌─────────────────┐  /api   ┌──────────────────────┐
 browser ──►│ web (nginx)  │─────────►│  React SPA      │────────►│ api  FastAPI gateway  │
            └──────────────┘          └─────────────────┘         │  JWT · RBAC · audit   │
                                                                  └───────┬───────┬──────┘
                                                     X-Internal-Token     │       │ SQLAlchemy
                                                                  ┌───────▼──┐ ┌──▼───────────┐
                                                                  │ ml       │ │ Postgres /   │
                                                                  │ FastAPI  │ │ SQLite (dev) │
                                                                  └────┬─────┘ └──────────────┘
                                                                       │
                                                        artifacts/runs/<run_id>/  registry.json
```

## Services

| Service | Responsibility | State |
|---|---|---|
| `apps/web` | Customer application journey and the underwriting console. Talks only to the gateway. | none |
| `services/api` | Authentication, role-based permissions, application intake, bureau adapter, identifier hashing, underwriter reviews, audit trail, live monitoring, proxying model operations to the ML service. | relational DB |
| `services/ml` | Training pipeline, file-backed model registry, real-time scoring, graph queries, training jobs. Internal only. | run artefacts on disk |

The gateway is the only public backend. The ML service accepts requests only with the shared
`X-Internal-Token` header and is not exposed by `docker-compose.yml`.

## Request flow: a new application

1. `POST /api/v1/applications`, validated by Pydantic (PAN format, consent required, ranges).
2. **Bureau adapter** (`app/services/bureau.py`) returns `EXT_SOURCE_1..3` (mocked, deterministic per PAN).
3. **Identity hashing**: phone, device fingerprint and address are normalised and HMAC-SHA256 hashed with a
   server-side salt. Raw values never reach the ML service or the database.
4. `POST /v1/score` on the ML service:
   features → inductive GraphSAGE embedding from the applicant's neighbours → XGBoost + LightGBM margins →
   isotonic calibration → risk engine (EL, rate, EMI, policy rules) → TreeSHAP reason codes. ~20–60 ms.
5. The gateway stores the application, the full scoring response (for replay and audit), and an audit event;
   the applicant gets their offer or adverse-action reasons.

## Data model (gateway)

`users` · `applications` (masked PII, audit-only attributes stored apart from the model payload) ·
`decisions` (one per application; PD, EL, rate, EMI, reason codes, full trace as JSON) ·
`reviews` (underwriter actions; `overrides_model` flag) · `audit_log` (append-only).

## Model lifecycle

* `python -m creditai_ml.cli train` (or **Train** in the console) writes a new run directory and registers it as a
  *candidate*. Candidates never replace production automatically.
* An admin promotes a run; the registry write is atomic (temp file + rename), the ML service warms the new
  predictor and starts serving it. The promotion is recorded in both the registry history and the audit log.
* Each run directory is self-contained: config, preprocessing, WoE binner, scorecard, both boosters, calibrator,
  GraphSAGE weights and neighbour store, applicant graph, metrics, curves and logs.

## Security model

| Concern | Control |
|---|---|
| Staff authentication | PBKDF2-SHA256 (240k iterations) + short-lived HS256 JWT |
| Authorisation | permission sets per role (`app/deps.py`); promotion is admin-only, reviews exclude risk analysts |
| Service-to-service | shared internal token; ML service not published |
| PII | masked email/phone, PAN last 4 only, identifiers hashed; protected attributes used only by the audit |
| Traceability | full scoring response stored per decision; audit log for logins, scoring, reviews, training, promotion |
| Transport | nginx adds security headers; deploy behind TLS |

## Scaling notes

The ML service is stateless apart from the read-only run artefacts, so it scales horizontally behind the gateway.
Graph lookup is an in-memory hash index; at production scale the identifier index would move to Redis or a
graph store with incremental updates, and training jobs to a queue (Celery/RQ) instead of a local subprocess.
