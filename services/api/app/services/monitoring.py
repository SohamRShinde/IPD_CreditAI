"""Live monitoring computed from stored decisions: volume, approval rate, PD drift, PSI and live fairness."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Application, Decision, Review, utcnow


def _psi(expected: list[float], actual: list[float]) -> float:
    total = 0.0
    for e, a in zip(expected, actual, strict=True):
        e, a = max(e, 1e-6), max(a, 1e-6)
        total += (a - e) * math.log(a / e)
    return total


def _hist(values: list[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) - 1)
    for v in values:
        v = min(max(v, edges[0]), edges[-1])
        for i in range(len(edges) - 1):
            if v < edges[i + 1] or i == len(edges) - 2:
                counts[i] += 1
                break
    n = max(len(values), 1)
    return [c / n for c in counts]


def _fairness(rows: list[tuple[str, str]], dir_t: float = 0.8, dpd_t: float = 0.1) -> dict:
    by = defaultdict(lambda: [0, 0])
    for group, status in rows:
        by[group][0] += 1
        by[group][1] += status == "APPROVE"
    groups = [{"group": g, "n": n, "approval_rate": round(a / n, 4)} for g, (n, a) in sorted(by.items()) if n]
    rates = [g["approval_rate"] for g in groups]
    if not rates or max(rates) == 0:
        return {"groups": groups, "disparate_impact_ratio": None, "demographic_parity_difference": None, "flagged": False}
    dir_, dpd = min(rates) / max(rates), max(rates) - min(rates)
    return {"groups": groups, "disparate_impact_ratio": round(dir_, 4), "demographic_parity_difference": round(dpd, 4),
            "flagged": dir_ < dir_t or dpd > dpd_t}


def overview(db: Session, days: int = 30) -> dict:
    since = utcnow() - timedelta(days=days)
    rows = db.execute(
        select(Application.created_at, Application.status, Decision.pd, Decision.expected_loss, Decision.ead,
               Decision.grade, Decision.latency_ms, Decision.decision)
        .join(Decision).where(Application.created_at >= since)
    ).all()
    n = len(rows)
    daily: dict[str, dict] = {}
    for d in range(days, -1, -1):
        key = (utcnow() - timedelta(days=d)).strftime("%Y-%m-%d")
        daily[key] = {"date": key, "applications": 0, "APPROVE": 0, "REFER": 0, "DECLINE": 0, "pd_sum": 0.0}
    grades: dict[str, int] = defaultdict(int)
    for created, status, pd_, *_rest in rows:
        k = created.strftime("%Y-%m-%d")
        if k in daily:
            daily[k]["applications"] += 1
            daily[k][status] += 1
            daily[k]["pd_sum"] += pd_
    for r in rows:
        grades[r.grade] += 1
    series = []
    for v in daily.values():
        c = v.pop("applications")
        pd_sum = v.pop("pd_sum")
        series.append({**v, "applications": c, "approval_rate": round(v["APPROVE"] / c, 4) if c else None,
                       "mean_pd": round(pd_sum / c, 4) if c else None})
    status_counts = defaultdict(int)
    for r in rows:
        status_counts[r.status] += 1
    lat = sorted(r.latency_ms for r in rows)
    return {
        "window_days": days,
        "applications": n,
        "approval_rate": round(status_counts["APPROVE"] / n, 4) if n else None,
        "refer_rate": round(status_counts["REFER"] / n, 4) if n else None,
        "decline_rate": round(status_counts["DECLINE"] / n, 4) if n else None,
        "mean_pd": round(sum(r.pd for r in rows) / n, 4) if n else None,
        "expected_loss": round(sum(r.expected_loss for r in rows), 0),
        "exposure": round(sum(r.ead for r in rows if r.status == "APPROVE"), 0),
        "latency_p50_ms": lat[len(lat) // 2] if lat else None,
        "latency_p95_ms": lat[int(len(lat) * 0.95)] if lat else None,
        "status_counts": dict(status_counts),
        "grades": [{"grade": g, "count": grades.get(g, 0)} for g in "ABCDEF"],
        "daily": series,
    }


def monitoring(db: Session, reference: dict, days: int = 30) -> dict:
    since = utcnow() - timedelta(days=days)
    rows = db.execute(
        select(Application.created_at, Application.status, Application.gender, Application.age_band,
               Decision.score, Decision.pd, Decision.decision, Decision.model_version)
        .join(Decision).where(Application.created_at >= since).order_by(Application.created_at)
    ).all()
    edges = reference.get("score_edges") or []
    psi_live, live_share, weekly = None, [], []
    if rows and edges:
        live_share = _hist([r.score for r in rows], edges)
        psi_live = round(_psi(reference["train_share"], live_share), 5)
        buckets: dict[str, list] = defaultdict(list)
        for r in rows:
            buckets[r.created_at.strftime("%G-W%V")].append(r.score)
        for wk, scores in sorted(buckets.items()):
            weekly.append({"week": wk, "n": len(scores),
                           "psi": round(_psi(reference["train_share"], _hist(scores, edges)), 5)})
    reviews = db.execute(select(Review.overrides_model)).scalars().all()
    return {
        "window_days": days,
        "n": len(rows),
        "psi": psi_live,
        "psi_status": None if psi_live is None else ("stable" if psi_live < 0.1 else "watch" if psi_live < 0.25 else "shift"),
        "score_distribution": {"edges": edges, "reference": reference.get("train_share", []), "live": live_share},
        "weekly_psi": weekly,
        "reference_approval_rate": reference.get("approval_rate_test"),
        "live_approval_rate": round(sum(r.status == "APPROVE" for r in rows) / len(rows), 4) if rows else None,
        "reference_mean_pd": reference.get("train_mean_pd"),
        "live_mean_pd": round(sum(r.pd for r in rows) / len(rows), 4) if rows else None,
        "override_rate": round(sum(reviews) / len(reviews), 4) if reviews else 0.0,
        "reviews": len(reviews),
        "fairness": {
            "CODE_GENDER": _fairness([(r.gender, r.status) for r in rows]),
            "AGE_BAND": _fairness([(r.age_band, r.status) for r in rows]),
        },
        "models_in_use": sorted({r.model_version for r in rows}),
    }
