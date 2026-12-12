"""Public, unauthenticated endpoints used by the customer-facing application journey."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Application
from ..db.session import get_db
from ..schemas.applications import ApplicationIn, ApplicationResult
from ..services import scoring
from ..services.ml_client import MLClient, get_ml

router = APIRouter(prefix="/api/v1/applications", tags=["applications"])


@router.post("", response_model=ApplicationResult, status_code=201)
def submit_application(body: ApplicationIn, db: Session = Depends(get_db), ml: MLClient = Depends(get_ml)) -> dict:
    app = scoring.submit(db, ml, body)
    return scoring.public_view(app)


@router.get("/{ref}", response_model=ApplicationResult)
def application_status(ref: str, db: Session = Depends(get_db)) -> dict:
    app = db.scalar(select(Application).where(Application.ref == ref.upper()))
    if app is None:
        raise HTTPException(404, "application not found")
    return scoring.public_view(app)
