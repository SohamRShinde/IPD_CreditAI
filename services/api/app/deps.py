from __future__ import annotations

from collections.abc import Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from .core.security import decode_token
from .db.models import User
from .db.session import get_db

bearer = HTTPBearer(auto_error=False)

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {"applications:read", "applications:review", "models:read", "models:promote", "models:train",
              "monitoring:read", "audit:read", "users:read", "simulate"},
    "underwriter": {"applications:read", "applications:review", "models:read", "monitoring:read", "simulate"},
    "risk_analyst": {"applications:read", "models:read", "models:train", "monitoring:read", "audit:read", "simulate"},
}


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> User:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not authenticated")
    try:
        claims = decode_token(creds.credentials)
    except jwt.PyJWTError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token") from e
    user = db.scalar(select(User).where(User.email == claims["sub"]))
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user disabled")
    return user


def require(permission: str) -> Callable[[User], User]:
    def checker(user: User = Depends(current_user)) -> User:
        if permission not in ROLE_PERMISSIONS.get(user.role, set()):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"role '{user.role}' lacks '{permission}'")
        return user

    return checker
