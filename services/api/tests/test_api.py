from app.core.security import hash_password, identity_hash, verify_password
from app.services import bureau

from .conftest import auth

APPLICATION = {
    "full_name": "Test Applicant", "email": "test@example.com", "phone": "9876543210", "pan": "ABCDE1234F",
    "date_of_birth": "1990-05-01", "gender": "F", "address_line": "12 MG Road", "city": "Pune", "pincode": "411001",
    "income_type": "Working", "employment_years": 6, "education": "Higher education", "family_status": "Married",
    "children": 1, "income_annual": 900000, "loan_amount": 500000, "term_months": 36, "purpose": "personal",
    "device_fingerprint": "fp-abcdef12", "consent_bureau": True,
}


def test_password_hashing_roundtrip():
    h = hash_password("s3cret-pass")
    assert h.startswith("pbkdf2_sha256$") and verify_password("s3cret-pass", h)
    assert not verify_password("wrong", h)


def test_identity_hash_is_normalised_and_salted():
    assert identity_hash("phone", "98765 43210") == identity_hash("phone", "9876543210")
    assert identity_hash("phone", "9876543210").startswith("PHN-h")
    assert identity_hash("device", "x") != identity_hash("phone", "x")


def test_bureau_mock_is_deterministic():
    a, b = bureau.pull("ABCDE1234F", 30), bureau.pull("abcde1234f", 30)
    assert a == b and 0 <= a["ext_source_2"] <= 1


def test_login_rejects_bad_password(ctx):
    client, _ = ctx
    assert client.post("/api/v1/auth/login", json={"email": "admin@t.local", "password": "nope"}).status_code == 401


def test_admin_requires_token(ctx):
    client, _ = ctx
    assert client.get("/api/v1/admin/applications").status_code == 401


def test_public_application_flow(ctx):
    client, fake = ctx
    r = client.post("/api/v1/applications", json=APPLICATION)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["ref"].startswith("CA-") and body["status"] in {"APPROVE", "DECLINE"}
    sent = fake.calls[-1]
    # raw identifiers never leave the gateway: only salted hashes reach the ML service
    assert sent["phone_hash"].startswith("PHN-h") and "9876543210" not in str(sent)
    assert "gender" in sent and "full_name" not in sent
    status = client.get(f"/api/v1/applications/{body['ref']}").json()
    assert status["ref"] == body["ref"]


def test_application_requires_consent(ctx):
    client, _ = ctx
    r = client.post("/api/v1/applications", json={**APPLICATION, "consent_bureau": False})
    assert r.status_code == 422


def test_underwriter_review_records_override_and_audit(ctx):
    client, _ = ctx
    ref = client.post("/api/v1/applications", json=APPLICATION).json()["ref"]
    h = auth(client, "uw@t.local")
    items = client.get("/api/v1/admin/applications", headers=h).json()["items"]
    app_id = next(i["id"] for i in items if i["ref"] == ref)
    model_decision = items[0]["model_decision"]
    action = "DECLINE" if model_decision == "APPROVE" else "APPROVE"
    r = client.post(f"/api/v1/admin/applications/{app_id}/review", json={"action": action, "note": "verified income"}, headers=h)
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == action and d["reviews"][0]["overrides_model"]
    assert any(e["action"] == "application.reviewed" for e in d["audit"])


def test_rbac_blocks_promotion_for_underwriter(ctx):
    client, _ = ctx
    r = client.post("/api/v1/admin/models/run-test/promote", headers=auth(client, "uw@t.local"))
    assert r.status_code == 403
    assert client.post("/api/v1/admin/models/run-test/promote", headers=auth(client, "admin@t.local")).status_code == 200


def test_risk_analyst_cannot_review(ctx):
    client, _ = ctx
    client.post("/api/v1/applications", json=APPLICATION)
    h = auth(client, "risk@t.local")
    app_id = client.get("/api/v1/admin/applications", headers=h).json()["items"][0]["id"]
    r = client.post(f"/api/v1/admin/applications/{app_id}/review", json={"action": "APPROVE", "note": "x" * 5}, headers=h)
    assert r.status_code == 403


def test_overview_and_monitoring(ctx):
    client, _ = ctx
    for _ in range(3):
        client.post("/api/v1/applications", json=APPLICATION)
    h = auth(client, "admin@t.local")
    ov = client.get("/api/v1/admin/overview", headers=h).json()
    assert ov["applications"] == 3 and ov["approval_rate"] is not None
    mon = client.get("/api/v1/admin/monitoring", headers=h).json()
    assert mon["n"] == 3 and mon["psi"] is not None
