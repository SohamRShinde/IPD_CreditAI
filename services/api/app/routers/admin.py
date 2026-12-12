"""Back-office endpoints behind role-based access control."""

from __future__ import annotations

import platform
import time

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session, selectinload

from .. import __version__
from ..db.models import Application, AuditLog, Decision, Review, User
from ..db.session import engine, get_db
from ..deps import require
from ..routers.auth import user_view
from ..schemas.applications import ReviewIn, SimulateIn, TrainIn
from ..services import monitoring as mon
from ..services.ml_client import MLClient, get_ml

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])
_started = time.time()


# ------------------------------------------------------------------------------------------ dashboard
@router.get("/overview")
def overview(days: int = Query(30, ge=1, le=365), db: Session = Depends(get_db),
             _=Depends(require("applications:read")), ml: MLClient = Depends(get_ml)) -> dict:
    data = mon.overview(db, days)
    recent = db.scalars(select(Application).options(selectinload(Application.decision))
                        .order_by(Application.created_at.desc()).limit(8)).all()
    data["recent"] = [_row(a) for a in recent]
    try:
        reg = ml.models()
        prod = next((r for r in reg["runs"] if r["run_id"] == reg.get("production")), None)
    except HTTPException:
        prod = None
    data["production_model"] = prod
    data["pending_reviews"] = db.scalar(
        select(func.count(Application.id)).where(Application.status == "REFER", ~Application.reviews.any()))
    return data


# ------------------------------------------------------------------------------------------ applications
def _row(a: Application) -> dict:
    d = a.decision
    return {"id": a.id, "ref": a.ref, "created_at": a.created_at.isoformat(timespec="seconds"),
            "applicant_name": a.applicant_name, "city": a.city, "amount": a.amount, "term_months": a.term_months,
            "status": a.status, "model_decision": d.decision if d else None, "pd": d.pd if d else None,
            "score": d.score if d else None, "grade": d.grade if d else None, "channel": a.channel,
            "expected_loss": d.expected_loss if d else None, "reviewed": bool(a.reviews)}


@router.get("/applications")
def list_applications(
    status: str | None = None, grade: str | None = None, q: str | None = None, channel: str | None = None,
    page: int = Query(1, ge=1), size: int = Query(25, ge=1, le=200), sort: str = "-created_at",
    db: Session = Depends(get_db), _=Depends(require("applications:read")),
) -> dict:
    stmt = select(Application).join(Decision).options(selectinload(Application.decision),
                                                      selectinload(Application.reviews))
    if status:
        stmt = stmt.where(Application.status == status.upper())
    if grade:
        stmt = stmt.where(Decision.grade == grade.upper())
    if channel:
        stmt = stmt.where(Application.channel == channel)
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(or_(Application.ref.ilike(like), Application.applicant_name.ilike(like),
                              Application.city.ilike(like)))
    col = {"created_at": Application.created_at, "pd": Decision.pd, "amount": Application.amount,
           "score": Decision.score}.get(sort.lstrip("-"), Application.created_at)
    stmt = stmt.order_by(col.desc() if sort.startswith("-") else col.asc())
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery()))
    items = db.scalars(stmt.offset((page - 1) * size).limit(size)).all()
    return {"total": total, "page": page, "size": size, "items": [_row(a) for a in items]}


@router.get("/applications/{app_id}")
def get_application(app_id: int, db: Session = Depends(get_db), _=Depends(require("applications:read"))) -> dict:
    a = db.get(Application, app_id)
    if a is None:
        raise HTTPException(404, "application not found")
    return {
        **_row(a),
        "email_masked": a.email_masked, "phone_masked": a.phone_masked, "pan_last4": a.pan_last4,
        "purpose": a.purpose, "income_annual": a.income_annual, "gender": a.gender, "age_band": a.age_band,
        "actual_outcome": a.actual_outcome, "model_payload": a.model_payload,
        "decision": a.decision.detail if a.decision else None,
        "reviews": [{"id": r.id, "at": r.created_at.isoformat(timespec="seconds"), "action": r.action,
                     "note": r.note, "reviewer": r.reviewer.name, "overrides_model": r.overrides_model}
                    for r in a.reviews],
        "audit": [{"at": e.at.isoformat(timespec="seconds"), "actor": e.actor, "action": e.action, "details": e.details}
                  for e in db.scalars(select(AuditLog).where(AuditLog.entity == a.ref).order_by(AuditLog.at)).all()],
    }


@router.post("/applications/{app_id}/review")
def review_application(app_id: int, body: ReviewIn, db: Session = Depends(get_db),
                       user: User = Depends(require("applications:review"))) -> dict:
    a = db.get(Application, app_id)
    if a is None:
        raise HTTPException(404, "application not found")
    overrides = body.action != a.decision.decision
    db.add(Review(application_id=a.id, reviewer_id=user.id, action=body.action, note=body.note,
                  overrides_model=overrides))
    previous = a.status
    a.status = body.action
    db.add(AuditLog(actor=user.email, action="application.reviewed", entity=a.ref,
                    details={"from": previous, "to": body.action, "model": a.decision.decision,
                             "override": overrides, "note": body.note[:200]}))
    db.commit()
    return get_application(app_id, db)


# ------------------------------------------------------------------------------------------ what-if lab
@router.post("/simulate")
def simulate(body: SimulateIn, ml: MLClient = Depends(get_ml), _=Depends(require("simulate"))) -> dict:
    payload = body.model_dump(exclude={"run_id"})
    return ml.score(payload, run_id=body.run_id)


# ------------------------------------------------------------------------------------------ models
@router.get("/models")
def models(ml: MLClient = Depends(get_ml), _=Depends(require("models:read"))) -> dict:
    return ml.models()


@router.get("/models/{run_id}")
def model(run_id: str, sections: str | None = None, ml: MLClient = Depends(get_ml),
          _=Depends(require("models:read"))) -> dict:
    return ml.model(run_id, sections)


@router.get("/models/{run_id}/log")
def model_log(run_id: str, ml: MLClient = Depends(get_ml), _=Depends(require("models:read"))) -> dict:
    return ml.model_log(run_id)


@router.post("/models/{run_id}/promote")
def promote(run_id: str, db: Session = Depends(get_db), ml: MLClient = Depends(get_ml),
            user: User = Depends(require("models:promote"))) -> dict:
    reg = ml.promote(run_id, by=user.email)
    db.add(AuditLog(actor=user.email, action="model.promoted", entity=run_id, details={}))
    db.commit()
    return reg


@router.get("/pipeline/config")
def pipeline_config(ml: MLClient = Depends(get_ml), _=Depends(require("models:read"))) -> dict:
    return ml.config()


@router.post("/training", status_code=202)
def start_training(body: TrainIn, db: Session = Depends(get_db), ml: MLClient = Depends(get_ml),
                   user: User = Depends(require("models:train"))) -> dict:
    job = ml.start_training(body.n_trials, body.graph_method, by=user.email)
    db.add(AuditLog(actor=user.email, action="model.training_started", entity=job["run_id"],
                    details=body.model_dump()))
    db.commit()
    return job


@router.get("/training/jobs")
def training_jobs(ml: MLClient = Depends(get_ml), _=Depends(require("models:read"))) -> list:
    return ml.jobs()


@router.get("/training/jobs/{job_id}")
def training_job(job_id: str, ml: MLClient = Depends(get_ml), _=Depends(require("models:read"))) -> dict:
    return ml.job(job_id)


# ------------------------------------------------------------------------------------------ graph
@router.get("/graph/neighbourhood/{applicant_id}")
def graph_neighbourhood(applicant_id: int, ml: MLClient = Depends(get_ml),
                        _=Depends(require("applications:read"))) -> dict:
    return ml.neighbourhood(applicant_id)


@router.get("/graph/scenarios")
def graph_scenarios(ml: MLClient = Depends(get_ml), _=Depends(require("simulate"))) -> list:
    return ml.scenarios()


# ------------------------------------------------------------------------------------------ monitoring
_reference_cache: dict[str, dict] = {}


def _reference(ml: MLClient, run_id: str) -> dict:
    """Training score distribution for a run; immutable once a run exists, so cache it per run id."""
    if run_id not in _reference_cache:
        _reference_cache[run_id] = ml.model(run_id, "reference").get("reference", {})
    return _reference_cache[run_id]


@router.get("/monitoring")
def monitoring(days: int = Query(30, ge=1, le=365), db: Session = Depends(get_db), ml: MLClient = Depends(get_ml),
               _=Depends(require("monitoring:read"))) -> dict:
    prod = ml.models().get("production")
    ref = _reference(ml, prod) if prod else {}
    return {"production_model": prod, **mon.monitoring(db, ref, days)}


# ------------------------------------------------------------------------------------------ audit & users
@router.get("/audit")
def audit(page: int = Query(1, ge=1), size: int = Query(50, le=200), action: str | None = None,
          db: Session = Depends(get_db), _=Depends(require("audit:read"))) -> dict:
    stmt = select(AuditLog)
    if action:
        stmt = stmt.where(AuditLog.action.like(f"{action}%"))
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(stmt.order_by(AuditLog.at.desc(), AuditLog.id.desc()).offset((page - 1) * size).limit(size)).all()
    return {"total": total, "page": page, "size": size,
            "items": [{"id": r.id, "at": r.at.isoformat(timespec="seconds"), "actor": r.actor, "action": r.action,
                       "entity": r.entity, "details": r.details} for r in rows]}


@router.get("/users")
def users(db: Session = Depends(get_db), _=Depends(require("users:read"))) -> list:
    return [user_view(u) for u in db.scalars(select(User).order_by(User.id)).all()]


# ------------------------------------------------------------------------------------------ system
@router.get("/system")
def system(db: Session = Depends(get_db), ml: MLClient = Depends(get_ml),
           _=Depends(require("models:read"))) -> dict:
    t0 = time.perf_counter()
    db.execute(text("SELECT 1"))
    db_ms = round((time.perf_counter() - t0) * 1000, 2)
    t0 = time.perf_counter()
    try:
        ml_health = ml.health()
        ml_health["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except HTTPException as e:
        ml_health = {"status": "down", "error": e.detail}
    counts = {name: db.scalar(select(func.count()).select_from(model)) for name, model in
              [("users", User), ("applications", Application), ("decisions", Decision), ("reviews", Review),
               ("audit_log", AuditLog)]}
    return {
        "services": [
            {"name": "web", "kind": "React 18 + Vite SPA", "port": 5173, "status": "ok"},
            {"name": "api", "kind": "FastAPI gateway", "port": 8000, "status": "ok", "version": __version__,
             "uptime_s": round(time.time() - _started, 1), "python": platform.python_version()},
            {"name": "ml", "kind": "FastAPI ML service", "port": 8001, **ml_health},
            {"name": "db", "kind": engine.dialect.name, "status": "ok", "latency_ms": db_ms},
        ],
        "tables": counts,
    }
