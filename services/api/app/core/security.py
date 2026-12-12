"""Password hashing (PBKDF2-SHA256, stdlib) and JWT access tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from datetime import UTC, datetime, timedelta

import jwt

from .config import get_settings

ITERATIONS = 240_000


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, iters, salt_b64, hash_b64 = encoded.split("$")
    except ValueError:
        return False
    if algo != "pbkdf2_sha256":
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt_b64), int(iters))
    return hmac.compare_digest(dk, base64.b64decode(hash_b64))


def create_access_token(sub: str, role: str) -> tuple[str, datetime]:
    s = get_settings()
    exp = datetime.now(UTC) + timedelta(minutes=s.jwt_ttl_minutes)
    token = jwt.encode({"sub": sub, "role": role, "exp": exp}, s.jwt_secret, algorithm="HS256")
    return token, exp


def decode_token(token: str) -> dict:
    return jwt.decode(token, get_settings().jwt_secret, algorithms=["HS256"])


def identity_hash(kind: str, value: str) -> str:
    """Salted hash for relational identifiers (device, phone, address). Raw values are never stored."""
    norm = "".join(value.lower().split())
    digest = hmac.new(get_settings().identity_salt.encode(), f"{kind}:{norm}".encode(), hashlib.sha256).hexdigest()
    prefix = {"device": "DEV", "phone": "PHN", "address": "ADR"}[kind]
    return f"{prefix}-h{digest[:12]}"
