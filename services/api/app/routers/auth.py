from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.security import create_access_token, verify_password
from ..db.models import AuditLog, User, utcnow
from ..db.session import get_db
from ..deps import ROLE_PERMISSIONS, current_user
from ..schemas.applications import LoginIn

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def user_view(u: User) -> dict:
    return {"id": u.id, "email": u.email, "name": u.name, "role": u.role,
            "permissions": sorted(ROLE_PERMISSIONS.get(u.role, set())),
            "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None}


@router.post("/login")
def login(body: LoginIn, db: Session = Depends(get_db)) -> dict:
    user = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    if user is None or not user.is_active or not verify_password(body.password, user.password_hash):
        db.add(AuditLog(actor=body.email[:200], action="auth.login_failed", entity="user"))
        db.commit()
        raise HTTPException(401, "invalid email or password")
    token, exp = create_access_token(user.email, user.role)
    user.last_login_at = utcnow()
    db.add(AuditLog(actor=user.email, action="auth.login", entity="user"))
    db.commit()
    return {"access_token": token, "token_type": "bearer", "expires_at": exp.isoformat(), "user": user_view(user)}


@router.get("/me")
def me(user: User = Depends(current_user)) -> dict:
    return user_view(user)
