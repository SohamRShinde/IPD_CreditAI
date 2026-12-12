"""Application intake: bureau pull -> identifier hashing -> ML scoring -> persistence -> audit."""

from __future__ import annotations

import secrets
from datetime import UTC, date, datetime

from sqlalchemy.orm import Session

from ..core.security import identity_hash
from ..db.models import Application, AuditLog, Decision
from ..schemas.applications import ApplicationIn
from . import bureau
from .ml_client import MLClient

MESSAGES = {
    "APPROVE": "Congratulations - your loan is approved in principle. Final sanction follows document verification.",
    "REFER": "Your application needs a quick manual review by our credit team. We will contact you within 24 hours.",
    "DECLINE": "We are unable to approve this application at present. The main reasons are listed below.",
}


def new_ref() -> str:
    return f"CA-{datetime.now(UTC):%y%m}-{secrets.token_hex(3).upper()}"


def mask_email(e: str) -> str:
    user, _, domain = e.partition("@")
    return f"{user[:2]}***@{domain}"


def mask_phone(p: str) -> str:
    digits = "".join(c for c in p if c.isdigit())
    return f"******{digits[-4:]}"


def age_on(dob: date, today: date | None = None) -> float:
    today = today or datetime.now(UTC).date()
    return round((today - dob).days / 365.25, 2)


def build_payload(a: ApplicationIn) -> tuple[dict, dict]:
    age = age_on(a.date_of_birth)
    file = bureau.pull(a.pan, age)
    payload = {
        "gender": a.gender,
        "age_years": age,
        "employment_years": a.employment_years if a.income_type != "Pensioner" else None,
        "income_type": a.income_type,
        "education": a.education,
        "family_status": a.family_status,
        "children": a.children,
        "region_rating": bureau.region_rating(a.pincode),
        "income_annual": a.income_annual,
        "credit_amount": a.loan_amount,
        "term_months": a.term_months,
        "ext_source_1": file["ext_source_1"],
        "ext_source_2": file["ext_source_2"],
        "ext_source_3": file["ext_source_3"],
        "device_id": identity_hash("device", a.device_fingerprint),
        "phone_hash": identity_hash("phone", a.phone[-10:]),
        "address_hash": identity_hash("address", f"{a.address_line}|{a.pincode}"),
        "co_borrower_id": int(a.co_applicant_ref) if a.co_applicant_ref and a.co_applicant_ref.isdigit() else None,
    }
    return payload, file


def persist(db: Session, *, payload: dict, result: dict, name: str, email_masked: str, phone_masked: str,
            pan_last4: str, city: str, purpose: str, channel: str, actor: str,
            created_at: datetime | None = None, actual_outcome: int | None = None) -> Application:
    app = Application(
        ref=new_ref(), channel=channel, applicant_name=name, email_masked=email_masked, phone_masked=phone_masked,
        pan_last4=pan_last4, city=city, purpose=purpose, amount=payload["credit_amount"],
        term_months=payload["term_months"], income_annual=payload["income_annual"],
        gender=result["protected"]["gender"], age_band=result["protected"]["age_band"],
        model_payload=payload, status=result["decision"], actual_outcome=actual_outcome,
    )
    if created_at:
        app.created_at = created_at
    app.decision = Decision(
        model_version=result["model_version"], graph_method=result["graph_method"], pd=result["pd"],
        score=result["score"], grade=result["grade"], decision=result["decision"], lgd=result["lgd"],
        ead=result["ead"], expected_loss=result["expected_loss"], interest_rate=result["interest_rate"],
        emi=result["emi"], latency_ms=result["latency_ms"],
        reason_codes=[r for r in result["explanation"]["reasons"] if r["adverse"]],
        detail=result,
    )
    if created_at:
        app.decision.created_at = created_at
    db.add(app)
    db.flush()
    db.add(AuditLog(actor=actor, action="application.scored", entity=app.ref,
                    details={"decision": result["decision"], "pd": result["pd"], "model": result["model_version"],
                             "channel": channel}, **({"at": created_at} if created_at else {})))
    return app


def submit(db: Session, ml: MLClient, a: ApplicationIn) -> Application:
    payload, file = build_payload(a)
    result = ml.score(payload)
    app = persist(db, payload=payload, result=result, name=a.full_name, email_masked=mask_email(a.email),
                  phone_masked=mask_phone(a.phone), pan_last4=a.pan[-4:].upper(), city=a.city, purpose=a.purpose,
                  channel="web", actor="applicant")
    app.decision.detail = {**result, "bureau": file}
    db.commit()
    return app


def public_view(app: Application) -> dict:
    d = app.decision
    offer = None
    if app.status in ("APPROVE", "REFER"):
        offer = {"amount": app.amount, "term_months": app.term_months, "interest_rate": d.interest_rate, "emi": d.emi}
    reasons = [r["text"] for r in d.reason_codes[:4]] if app.status in ("DECLINE", "REFER") else []
    return {"ref": app.ref, "status": app.status, "decision": d.decision, "message": MESSAGES[app.status],
            "offer": offer, "reasons": reasons, "submitted_at": app.created_at.isoformat(timespec="seconds")}
