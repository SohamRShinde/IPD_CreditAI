# API reference

Interactive schemas: `http://localhost:8000/docs` (gateway) and `http://localhost:8001/docs` (ML service).

## Gateway (`services/api`, port 8000)

### Public

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/applications` | Submit an application. Returns `ref`, decision, offer (rate, EMI) or adverse-action reasons. |
| GET | `/api/v1/applications/{ref}` | Status for the applicant. |

### Auth

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/auth/login` | `{email, password}` → `{access_token, user}` |
| GET | `/api/v1/auth/me` | Current user and permissions |

### Admin (Bearer token; permission in brackets)

| Method | Path | Permission |
|---|---|---|
| GET | `/api/v1/admin/overview?days=` | applications:read |
| GET | `/api/v1/admin/applications?status=&grade=&q=&page=&size=&sort=` | applications:read |
| GET | `/api/v1/admin/applications/{id}` | applications:read |
| POST | `/api/v1/admin/applications/{id}/review` `{action, note}` | applications:review |
| POST | `/api/v1/admin/simulate` (raw scoring payload) | simulate |
| GET | `/api/v1/admin/models`, `/models/{run}`, `/models/{run}/log` | models:read |
| POST | `/api/v1/admin/models/{run}/promote` | models:promote |
| POST | `/api/v1/admin/training` `{n_trials, graph_method}` | models:train |
| GET | `/api/v1/admin/training/jobs[/{id}]` | models:read |
| GET | `/api/v1/admin/pipeline/config` | models:read |
| GET | `/api/v1/admin/graph/neighbourhood/{applicant_id}` | applications:read |
| GET | `/api/v1/admin/graph/scenarios` | simulate |
| GET | `/api/v1/admin/monitoring?days=` | monitoring:read |
| GET | `/api/v1/admin/audit?action=&page=` | audit:read |
| GET | `/api/v1/admin/users` | users:read |
| GET | `/api/v1/admin/system` | models:read |

Errors use FastAPI's `{"detail": ...}`. ML-service failures surface as 502/503 from the gateway.

## ML service (`services/ml`, port 8001, internal)

All routes except `/health` require `X-Internal-Token`.

| Method | Path | Description |
|---|---|---|
| POST | `/v1/score?run_id=` | Score one applicant (production model unless `run_id`). |
| GET | `/v1/models` | Registry |
| GET | `/v1/models/{run}?sections=metrics,curves,...` | Run report artefacts |
| GET | `/v1/models/{run}/log` | `run.log` tail |
| POST | `/v1/models/{run}/promote` | Make a run production |
| POST | `/v1/jobs/train` · GET `/v1/jobs[/{id}]` | Start / poll a training subprocess |
| GET | `/v1/graph/neighbourhood/{id}` · `/v1/graph/scenarios` | Graph queries |
| GET | `/v1/holdout/sample?n=` | Held-out applicants (used by the seeder) |
| GET | `/v1/config` | Current `pipeline.toml` |

### Scoring response (abridged)

```json
{
  "model_version": "run-20261211-183655", "graph_method": "graphsage",
  "pd": 0.1225, "pd_raw": 0.1093, "score": 544, "grade": "D", "decision": "REFER",
  "lgd": 0.45, "ead": 250000, "expected_loss": 13781, "interest_rate": 0.1728, "emi": 9309,
  "policy_rules": [{"rule": "FOIR", "passed": true, "...": "..."}],
  "explanation": {
    "base_value": -2.41, "output_value": -2.10,
    "contributions": [{"group": "graph", "code": "R07", "label": "Linked applicants", "value": 1.67, "features": []}],
    "reasons": [{"code": "R07", "adverse": true, "text": "Shares identifiers with 1 applicant who defaulted"}]
  },
  "graph": {"neighbour_count": 7, "defaulted_neighbours": 1, "by_type": {"device": 3, "phone": 4}},
  "scorecard": {"pd": 0.0211, "score": 598, "points": []},
  "latency_ms": 41.3
}
```

### Reason codes

| Code | Driver | Code | Driver |
|---|---|---|---|
| R01 | bureau score level | R08 | bureau coverage (thin file) |
| R02 | repayment affordability | R09 | education |
| R03 | loan size vs income | R10 | region rating |
| R04 | employment history | R11 | household profile |
| R05 | age / length of history | R12 | income level |
| R06 | bureau score consistency | R13 | loan tenure |
| R07 | linked applicants (graph) | | |
