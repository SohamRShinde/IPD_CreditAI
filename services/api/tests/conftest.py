"""API tests run against an in-memory SQLite database and a fake ML service."""

import os

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["JWT_SECRET"] = "test-secret"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.core.security import hash_password  # noqa: E402
from app.db import models  # noqa: E402
from app.db.session import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services.ml_client import get_ml  # noqa: E402

TEST_PASSWORD = "pw-123456"


def fake_score(payload: dict) -> dict:
    pd_ = 0.03 if (payload.get("ext_source_2") or 0.5) > 0.5 else 0.3
    decision = "APPROVE" if pd_ < 0.08 else "DECLINE"
    return {
        "model_version": "run-test", "graph_method": "graphsage", "pd": pd_, "pd_raw": pd_,
        "components": {"xgb": pd_, "lgb": pd_}, "score": 600, "grade": "B" if pd_ < 0.08 else "F",
        "decision": decision, "policy_rules": [], "lgd": 0.45, "ead": payload["credit_amount"],
        "expected_loss": pd_ * 0.45 * payload["credit_amount"], "interest_rate": 0.13, "emi": 1000.0,
        "rate_breakdown": {},
        "explanation": {"base_value": -2.4, "output_value": -2.0, "contributions": [],
                        "reasons": [{"code": "R01", "group": "bureau", "impact": 0.5, "adverse": True,
                                     "text": "Low bureau scores"}]},
        "graph": {"neighbour_count": 0, "defaulted_neighbours": 0, "neighbours": []},
        "scorecard": {"pd": pd_, "score": 600, "points": []}, "features": {}, "feature_labels": {},
        "protected": {"gender": payload["gender"], "age_band": "25-34"}, "latency_ms": 5.0,
    }


class FakeML:
    def __init__(self):
        self.calls: list[dict] = []

    def score(self, payload, run_id=None):
        self.calls.append(payload)
        return fake_score(payload)

    def models(self):
        return {"production": "run-test", "runs": [{"run_id": "run-test", "status": "production"}]}

    def model(self, run_id, sections=None):
        return {"run_id": run_id, "reference": {"score_edges": [300, 500, 600, 900], "train_share": [0.2, 0.5, 0.3]}}

    def promote(self, run_id, by):
        return {"production": run_id}

    def health(self):
        return {"status": "ok"}


@pytest.fixture()
def ctx():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    with Session() as db:
        for email, role in [("admin@t.local", "admin"), ("uw@t.local", "underwriter"), ("risk@t.local", "risk_analyst")]:
            db.add(models.User(email=email, name=role, role=role, password_hash=hash_password(TEST_PASSWORD)))
        db.commit()

    def _db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    fake = FakeML()
    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_ml] = lambda: fake
    with TestClient(app) as c:
        yield c, fake
    app.dependency_overrides.clear()


def auth(client, email):
    r = client.post("/api/v1/auth/login", json={"email": email, "password": TEST_PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}
