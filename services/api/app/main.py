"""CreditAI API gateway.

Public:  POST /api/v1/applications, GET /api/v1/applications/{ref}
Auth:    POST /api/v1/auth/login, GET /api/v1/auth/me
Admin:   /api/v1/admin/*  (JWT + role-based permissions)
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .core.config import get_settings
from .db.session import init_db
from .routers import admin, auth, public

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("creditai.api")

settings = get_settings()
app = FastAPI(title=settings.app_name, version=__version__,
              description="Gateway for the CreditAI credit-decisioning platform")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["server-timing"] = f"app;dur={ms:.1f}"
    if request.url.path.startswith("/api/"):
        log.info("%s %s %s %.1fms rid=%s", request.method, request.url.path, response.status_code, ms, rid)
    return response


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "api", "version": __version__}


app.include_router(auth.router)
app.include_router(public.router)
app.include_router(admin.router)
