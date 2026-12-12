"""Relational schema (report, Section 5.3: APPLICATIONS, PREDICTIONS, MODEL_REGISTRY, FAIRNESS_AUDIT).

Model registry and fairness reports live with the ML service's run artefacts;
this database holds the operational side: users, applications, decisions,
underwriter reviews and the audit trail.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .session import Base


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(32))  # admin | underwriter | risk_analyst
    password_hash: Mapped[str] = mapped_column(String(200))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Application(Base):
    __tablename__ = "applications"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ref: Mapped[str] = mapped_column(String(24), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    channel: Mapped[str] = mapped_column(String(16), default="web")  # web | api | seed
    applicant_name: Mapped[str] = mapped_column(String(120))
    email_masked: Mapped[str] = mapped_column(String(120))
    phone_masked: Mapped[str] = mapped_column(String(32))
    pan_last4: Mapped[str] = mapped_column(String(8))
    city: Mapped[str] = mapped_column(String(64), default="")
    purpose: Mapped[str] = mapped_column(String(64), default="personal")
    amount: Mapped[float] = mapped_column(Float)
    term_months: Mapped[int] = mapped_column(Integer)
    income_annual: Mapped[float] = mapped_column(Float)
    # audit-only attributes, stored separately from the model payload
    gender: Mapped[str] = mapped_column(String(4))
    age_band: Mapped[str] = mapped_column(String(8))
    model_payload: Mapped[dict] = mapped_column(JSON)  # exact input sent to the scoring service
    status: Mapped[str] = mapped_column(String(16), index=True)  # APPROVE | REFER | DECLINE (final)
    actual_outcome: Mapped[int | None] = mapped_column(Integer, nullable=True)  # known for seeded back-test rows

    decision: Mapped[Decision] = relationship(back_populates="application", uselist=False, cascade="all, delete-orphan")
    reviews: Mapped[list[Review]] = relationship(back_populates="application", cascade="all, delete-orphan",
                                                 order_by="Review.created_at")


class Decision(Base):
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    model_version: Mapped[str] = mapped_column(String(40), index=True)
    graph_method: Mapped[str] = mapped_column(String(16))
    pd: Mapped[float] = mapped_column(Float)
    score: Mapped[int] = mapped_column(Integer)
    grade: Mapped[str] = mapped_column(String(2))
    decision: Mapped[str] = mapped_column(String(16), index=True)  # model / policy recommendation
    lgd: Mapped[float] = mapped_column(Float)
    ead: Mapped[float] = mapped_column(Float)
    expected_loss: Mapped[float] = mapped_column(Float)
    interest_rate: Mapped[float] = mapped_column(Float)
    emi: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)
    reason_codes: Mapped[list] = mapped_column(JSON)
    detail: Mapped[dict] = mapped_column(JSON)  # full scoring response for audit/replay

    application: Mapped[Application] = relationship(back_populates="decision")


class Review(Base):
    __tablename__ = "reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"), index=True)
    reviewer_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    action: Mapped[str] = mapped_column(String(16))  # APPROVE | DECLINE | REFER
    note: Mapped[str] = mapped_column(Text, default="")
    overrides_model: Mapped[bool] = mapped_column(Boolean, default=False)

    application: Mapped[Application] = relationship(back_populates="reviews")
    reviewer: Mapped[User] = relationship()


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(200))
    action: Mapped[str] = mapped_column(String(64), index=True)
    entity: Mapped[str] = mapped_column(String(64), default="")
    details: Mapped[dict] = mapped_column(JSON, default=dict)
