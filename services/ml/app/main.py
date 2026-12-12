"""CreditAI ML service: real-time scoring, model registry and training jobs.

Internal service - only the API gateway talks to it. Every request except
``/health`` must carry the shared ``X-Internal-Token`` header.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query

from creditai_ml import __version__, registry
from creditai_ml.config import DEFAULT_CONFIG, RUNS_DIR
from creditai_ml.predictor import Predictor, payload_from_raw
from creditai_ml.schema import EDGE_TYPES

from .jobs import JobManager
from .schemas import ApplicantIn, PromoteIn, TrainJobIn

log = logging.getLogger("creditai.ml")
INTERNAL_TOKEN = os.environ.get("ML_INTERNAL_TOKEN", "dev-internal-token")
REPORT_FILES = ["manifest", "metrics", "curves", "woe", "scorecard", "importance", "fairness", "graph", "tuning",
                "risk", "reference", "data", "stages", "config"]

app = FastAPI(title="CreditAI ML Service", version=__version__)
jobs = JobManager()
_cache: OrderedDict[str, Predictor] = OrderedDict()
_started = time.time()


def require_token(x_internal_token: str = Header("")) -> None:
    if x_internal_token != INTERNAL_TOKEN:
        raise HTTPException(401, "invalid internal token")


def predictor(run_id: str | None = None) -> Predictor:
    run_id = run_id or registry.read().get("production")
    if not run_id:
        raise HTTPException(503, "no production model; run `make train` first")
    if run_id not in _cache:
        if not (RUNS_DIR / run_id / "manifest.json").exists():
            raise HTTPException(404, f"run {run_id} not found")
        _cache[run_id] = Predictor(RUNS_DIR / run_id)
        while len(_cache) > 3:
            _cache.popitem(last=False)
    _cache.move_to_end(run_id)
    return _cache[run_id]


def _run_dir(run_id: str) -> Path:
    d = RUNS_DIR / run_id
    if not d.is_dir():
        raise HTTPException(404, f"run {run_id} not found")
    return d


@app.on_event("startup")
def _warm() -> None:
    try:
        predictor()
        log.info("loaded production model")
    except HTTPException as e:  # no model yet
        log.warning(e.detail)


# ------------------------------------------------------------------------------------------- health
@app.get("/health")
def health() -> dict:
    reg = registry.read()
    loaded = list(_cache)
    return {"status": "ok", "service": "ml", "version": __version__, "production_run": reg.get("production"),
            "loaded_runs": loaded, "uptime_s": round(time.time() - _started, 1),
            "running_jobs": sum(1 for j in jobs.list() if j["status"] == "running")}


# ------------------------------------------------------------------------------------------- scoring
@app.post("/v1/score", dependencies=[Depends(require_token)])
def score(body: ApplicantIn, run_id: str | None = None) -> dict:
    return predictor(run_id).score(body.model_dump())


# ------------------------------------------------------------------------------------------- registry
@app.get("/v1/models", dependencies=[Depends(require_token)])
def models() -> dict:
    return registry.read()


@app.get("/v1/models/{run_id}", dependencies=[Depends(require_token)])
def model_report(run_id: str, sections: str | None = None) -> dict:
    d = _run_dir(run_id)
    wanted = sections.split(",") if sections else REPORT_FILES
    out = {"run_id": run_id}
    for name in wanted:
        if name not in REPORT_FILES:
            continue
        p = d / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out


@app.get("/v1/models/{run_id}/log", dependencies=[Depends(require_token)])
def model_log(run_id: str, tail: int = 400) -> dict:
    p = _run_dir(run_id) / "run.log"
    lines = p.read_text().splitlines() if p.exists() else []
    return {"run_id": run_id, "lines": lines[-tail:]}


@app.post("/v1/models/{run_id}/promote", dependencies=[Depends(require_token)])
def promote(run_id: str, body: PromoteIn) -> dict:
    try:
        reg = registry.promote(run_id, by=body.by)
    except (KeyError, FileNotFoundError) as e:
        raise HTTPException(404, f"run {run_id} is not a completed, registered run") from e
    predictor(run_id)  # warm
    return reg


@app.get("/v1/config", dependencies=[Depends(require_token)])
def config() -> dict:
    return {"path": str(DEFAULT_CONFIG.relative_to(DEFAULT_CONFIG.parents[1])), "toml": DEFAULT_CONFIG.read_text()}


# ------------------------------------------------------------------------------------------- training jobs
@app.post("/v1/jobs/train", dependencies=[Depends(require_token)], status_code=202)
def start_job(body: TrainJobIn, requested_by: str = "admin") -> dict:
    try:
        return jobs.start(body.n_trials, body.graph_method, requested_by)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/v1/jobs", dependencies=[Depends(require_token)])
def list_jobs() -> list[dict]:
    return jobs.list()


@app.get("/v1/jobs/{job_id}", dependencies=[Depends(require_token)])
def get_job(job_id: str) -> dict:
    j = jobs.get(job_id)
    if j is None:
        # a run started from the CLI still has a stages.json we can show
        p = RUNS_DIR / job_id / "stages.json"
        if p.exists():
            return {"job_id": job_id, "run_id": job_id, "status": json.loads(p.read_text())["status"],
                    "progress": json.loads(p.read_text())}
        raise HTTPException(404, "job not found")
    return j


# ------------------------------------------------------------------------------------------- graph
@app.get("/v1/graph/neighbourhood/{applicant_id}", dependencies=[Depends(require_token)])
def neighbourhood(applicant_id: int, hops: int = Query(2, ge=1, le=2), limit: int = Query(60, le=200)) -> dict:
    P = predictor()
    g = P.graph
    if applicant_id not in g.id_to_idx:
        raise HTTPException(404, "applicant is not a node in the training graph")
    root = g.id_to_idx[applicant_id]
    nodes = {root: 0}
    frontier = [root]
    for h in range(1, hops + 1):
        nxt = []
        for v in frontier:
            for u in g.neighbours(v):
                if u not in nodes and len(nodes) < limit:
                    nodes[u] = h
                    nxt.append(u)
        frontier = nxt
    idx = np.array(list(nodes))
    mask = np.isin(g.src, idx) & np.isin(g.dst, idx) & (g.src < g.dst)
    outcome = {1: "defaulted", 0: "repaid", -1: "unknown"}
    return {
        "root": applicant_id,
        "nodes": [{"id": int(g.node_ids[i]), "hop": h, "outcome": outcome[int(P.known[i])]} for i, h in nodes.items()],
        "edges": [{"source": int(g.node_ids[a]), "target": int(g.node_ids[b]), "type": EDGE_TYPES[int(t)]}
                  for a, b, t in zip(g.src[mask], g.dst[mask], g.etype[mask], strict=True)],
    }


@app.get("/v1/graph/scenarios", dependencies=[Depends(require_token)])
def scenarios(limit: int = 8) -> list[dict]:
    """Shared identifiers whose known members defaulted - handy for demoing relational risk."""
    P = predictor()
    out = []
    for kind in ("device", "phone"):
        for token, members in P.graph.index[kind].items():
            if 4 <= len(members) <= P.graph.max_group_size:
                outcomes = P.known[members]
                bad = int((outcomes == 1).sum())
                if bad >= 2:
                    out.append({"kind": kind, "token": token, "members": len(members), "defaulted": bad,
                                "repaid": int((outcomes == 0).sum())})
    out.sort(key=lambda r: (-r["defaulted"], -r["members"]))
    return out[:limit]


# ------------------------------------------------------------------------------------------- data
@app.get("/v1/holdout/sample", dependencies=[Depends(require_token)])
def holdout_sample(n: int = Query(200, ge=1, le=5000), seed: int = 0) -> list[dict]:
    P = predictor()
    df = pd.read_csv(P.run_dir / "holdout.csv.gz")
    rows = df.sample(n=min(n, len(df)), random_state=seed)
    return [payload_from_raw(r) | {"actual_outcome": int(r["TARGET"])} for _, r in rows.iterrows()]
