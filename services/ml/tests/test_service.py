"""Service-level tests against the trained production run (skipped if no model has been trained)."""

import pytest
from fastapi.testclient import TestClient

from creditai_ml import registry

pytestmark = pytest.mark.skipif(registry.read().get("production") is None, reason="run `make train` first")

H = {"X-Internal-Token": "dev-internal-token"}
APPLICANT = {
    "gender": "F", "age_years": 36, "employment_years": 7, "income_type": "Working",
    "education": "Higher education", "family_status": "Married", "children": 1, "region_rating": 2,
    "income_annual": 900000, "credit_amount": 400000, "term_months": 36,
    "ext_source_1": None, "ext_source_2": 0.66, "ext_source_3": 0.61,
}


@pytest.fixture(scope="module")
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


def test_requires_internal_token(client):
    assert client.post("/v1/score", json=APPLICANT).status_code == 401


def test_score_contract(client):
    r = client.post("/v1/score", json=APPLICANT, headers=H)
    assert r.status_code == 200
    d = r.json()
    assert 0 < d["pd"] < 1 and d["decision"] in {"APPROVE", "REFER", "DECLINE"}
    assert d["expected_loss"] == pytest.approx(d["pd"] * d["lgd"] * d["ead"], rel=1e-3)
    e = d["explanation"]
    # TreeSHAP additivity holds on the grouped contributions too
    assert e["base_value"] + sum(c["value"] for c in e["contributions"]) == pytest.approx(e["output_value"], abs=1e-2)


def test_ring_identifier_raises_pd(client):
    scen = client.get("/v1/graph/scenarios", headers=H).json()
    if not scen:
        pytest.skip("no ring scenario available")
    base = client.post("/v1/score", json=APPLICANT, headers=H).json()
    key = "device_id" if scen[0]["kind"] == "device" else "phone_hash"
    linked = client.post("/v1/score", json={**APPLICANT, key: scen[0]["token"]}, headers=H).json()
    if linked["graph_method"] == "graphsage":
        assert linked["pd"] > base["pd"]
        assert linked["graph"]["defaulted_neighbours"] >= 2


def test_validation_rejects_bad_payload(client):
    assert client.post("/v1/score", json={**APPLICANT, "age_years": 5}, headers=H).status_code == 422
