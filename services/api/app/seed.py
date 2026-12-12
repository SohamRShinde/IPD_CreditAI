"""Seed development data: staff accounts and back-test traffic.

Back-test traffic replays held-out test applicants from the production model's
run through the live scoring service, spread over the last N days, so the
dashboard, monitoring and fairness pages have something to show. These rows
are marked ``channel = "seed"`` and carry the applicant's actual outcome.

    python -m app.seed --applications 400 --days 45
"""

from __future__ import annotations

import argparse
import random
from datetime import timedelta

from sqlalchemy import func, select

from .core.config import get_settings
from .core.security import hash_password
from .db.models import Application, AuditLog, Review, User, utcnow
from .db.session import SessionLocal, init_db
from .services.ml_client import MLClient
from .services.scoring import persist

STAFF = [
    ("admin@creditai.local", "Aarti Kulkarni", "admin"),
    ("underwriter@creditai.local", "Rohan Mehta", "underwriter"),
    ("risk@creditai.local", "Neha Iyer", "risk_analyst"),
]
FIRST = ["Aditya", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Karan", "Pooja", "Arjun", "Meera", "Siddharth",
         "Kavya", "Nikhil", "Ishita", "Manish", "Divya", "Sameer", "Riya", "Harsh", "Tanvi", "Amit", "Shruti",
         "Varun", "Neelam", "Yash", "Aisha", "Rakesh", "Swati", "Imran", "Lakshmi"]
LAST = ["Sharma", "Patel", "Iyer", "Deshmukh", "Reddy", "Nair", "Gupta", "Joshi", "Shah", "Kulkarni", "Singh",
        "Menon", "Pillai", "Chatterjee", "Bose", "Khan", "Rao", "Verma", "Mishra", "Sawant"]
CITIES = ["Mumbai", "Pune", "Thane", "Nagpur", "Nashik", "Bengaluru", "Hyderabad", "Chennai", "Delhi", "Ahmedabad",
          "Kolkata", "Jaipur", "Surat", "Indore"]
PURPOSES = ["personal", "home renovation", "education", "medical", "wedding", "consumer durable", "debt consolidation"]
NOTES = {
    "APPROVE": ["Salary slips verified, employer confirmed. Approving.", "Bank statements show stable inflows; ok to approve.",
                "Co-borrower income verified, affordability acceptable."],
    "DECLINE": ["Shared device linked to multiple defaulted accounts; declining.", "Income could not be verified.",
                "Existing obligations push FOIR above policy after verification."],
    "REFER": ["Requested 6 months of bank statements.", "Awaiting employment verification call-back."],
}


def seed_users(db) -> None:
    pw = get_settings().seed_password
    for email, name, role in STAFF:
        if db.scalar(select(User).where(User.email == email)) is None:
            db.add(User(email=email, name=name, role=role, password_hash=hash_password(pw)))
    db.commit()


def seed_applications(db, ml: MLClient, n: int, days: int, seed: int = 7) -> int:
    rng = random.Random(seed)
    sample = ml.holdout_sample(n, seed=seed)
    now = utcnow()
    reviewer = db.scalar(select(User).where(User.role == "underwriter"))
    created = 0
    for i, payload in enumerate(sample):
        outcome = payload.pop("actual_outcome")
        # weekday-heavy arrival pattern with volume growing towards today
        while True:
            back = rng.random() ** 1.4 * days  # denser toward today: volume grows over the window
            ts = now - timedelta(days=back, hours=rng.uniform(0, 10), minutes=rng.uniform(0, 59))
            if ts.weekday() < 5 or rng.random() < 0.45:
                break
        result = ml.score(payload)
        first, last = rng.choice(FIRST), rng.choice(LAST)
        app = persist(db, payload=payload, result=result, name=f"{first} {last}",
                      email_masked=f"{first[:2].lower()}***@example.com", phone_masked=f"******{rng.randint(1000, 9999)}",
                      pan_last4=f"{rng.randint(1000, 9999)}", city=rng.choice(CITIES), purpose=rng.choice(PURPOSES),
                      channel="seed", actor="seed", created_at=ts, actual_outcome=outcome)
        if result["decision"] == "REFER" and reviewer and rng.random() < 0.6:
            action = rng.choices(["APPROVE", "DECLINE", "REFER"], weights=[0.55, 0.3, 0.15])[0]
            at = ts + timedelta(hours=rng.uniform(1, 30))
            if at < now:
                db.add(Review(application_id=app.id, reviewer_id=reviewer.id, action=action,
                              note=rng.choice(NOTES[action]), overrides_model=action != "REFER", created_at=at))
                app.status = action
                db.add(AuditLog(actor=reviewer.email, action="application.reviewed", entity=app.ref, at=at,
                                details={"from": "REFER", "to": action, "model": "REFER", "override": action != "REFER"}))
        created += 1
        if i % 50 == 49:
            db.commit()
            print(f"  seeded {i + 1}/{len(sample)}")
    db.commit()
    return created


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--applications", type=int, default=400)
    ap.add_argument("--days", type=int, default=45)
    ap.add_argument("--force", action="store_true", help="seed applications even if some already exist")
    a = ap.parse_args()
    init_db()
    db = SessionLocal()
    seed_users(db)
    print(f"staff accounts ready ({', '.join(e for e, _, _ in STAFF)})")
    existing = db.scalar(select(func.count(Application.id)))
    if existing and not a.force:
        print(f"{existing} applications already present; skipping (use --force to add more)")
        return
    n = seed_applications(db, MLClient(timeout=30), a.applications, a.days)
    print(f"seeded {n} back-test applications over {a.days} days")


if __name__ == "__main__":
    main()
