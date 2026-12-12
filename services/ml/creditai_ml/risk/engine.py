"""Risk engine: Expected Loss, risk-based pricing, EMI and decision policy (paper, Eqs. 5-6).

Pricing is break-even plus margin rather than an arbitrary f(PD):

    rate = cost_of_funds + operating_cost + target_margin + PD * LGD / (1 - PD)

The last term is the annual credit-loss charge needed so that surviving
borrowers cover expected losses on the pool; the rate is then clipped to the
product's allowed band.
"""

from __future__ import annotations

import math

import numpy as np


def expected_loss(pd_: float, lgd: float, ead: float) -> float:
    return pd_ * lgd * ead


def risk_based_rate(pd_: float, risk: dict) -> float:
    pd_ = min(max(pd_, 1e-4), 0.95)
    rate = risk["cost_of_funds"] + risk["operating_cost"] + risk["target_margin"] + pd_ * risk["lgd"] / (1 - pd_)
    return float(min(max(rate, risk["min_rate"]), risk["max_rate"]))


def emi(principal: float, annual_rate: float, months: int) -> float:
    r = annual_rate / 12.0
    if r == 0:
        return principal / months
    f = (1 + r) ** months
    return principal * r * f / (f - 1)


def grade(pd_: float) -> str:
    for cut, g in [(0.02, "A"), (0.04, "B"), (0.08, "C"), (0.14, "D"), (0.20, "E")]:
        if pd_ < cut:
            return g
    return "F"


def score_points(pd_: float, pdo: float = 20, base_score: float = 600, base_odds: float = 50) -> int:
    pd_ = min(max(pd_, 1e-6), 1 - 1e-6)
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    return int(round(min(max(offset + factor * math.log((1 - pd_) / pd_), 300), 900)))


def decide(pd_: float, age: float, annuity_income: float, policy: dict) -> tuple[str, list[dict]]:
    """Apply hard policy rules, then PD cut-offs. Returns (decision, rules evaluated)."""
    rules = [
        {"rule": "MIN_AGE", "description": f"Applicant age >= {policy['min_age']}",
         "passed": age >= policy["min_age"], "effect": "decline"},
        {"rule": "MAX_AGE", "description": f"Applicant age <= {policy['max_age']}",
         "passed": age <= policy["max_age"], "effect": "decline"},
        {"rule": "FOIR", "description": f"Annuity / income <= {policy['max_annuity_income']:.0%}",
         "passed": annuity_income <= policy["max_annuity_income"], "effect": "decline"},
        {"rule": "PD_APPROVE", "description": f"Calibrated PD < {policy['approve_below']:.0%}",
         "passed": pd_ < policy["approve_below"], "effect": "approve"},
        {"rule": "PD_DECLINE", "description": f"Calibrated PD <= {policy['decline_above']:.0%}",
         "passed": pd_ <= policy["decline_above"], "effect": "decline"},
    ]
    if any(not r["passed"] for r in rules[:3]):
        return "DECLINE", rules
    if pd_ < policy["approve_below"]:
        return "APPROVE", rules
    if pd_ > policy["decline_above"]:
        return "DECLINE", rules
    return "REFER", rules


def price(pd_: float, credit: float, term: int, cfg: dict) -> dict:
    risk = cfg["risk"]
    ead = credit * risk["ccf"]
    rate = risk_based_rate(pd_, risk)
    return {
        "pd": round(pd_, 6),
        "lgd": risk["lgd"],
        "ead": round(ead, 2),
        "expected_loss": round(expected_loss(pd_, risk["lgd"], ead), 2),
        "interest_rate": round(rate, 5),
        "emi": round(emi(credit, rate, term), 2),
        "rate_breakdown": {
            "cost_of_funds": risk["cost_of_funds"],
            "operating_cost": risk["operating_cost"],
            "target_margin": risk["target_margin"],
            "credit_loss_charge": round(min(max(pd_, 1e-4), 0.95) * risk["lgd"] / (1 - min(max(pd_, 1e-4), 0.95)), 5),
        },
    }


def vector_decisions(pd_: np.ndarray, policy: dict) -> np.ndarray:
    return np.where(pd_ < policy["approve_below"], "APPROVE",
                    np.where(pd_ > policy["decline_above"], "DECLINE", "REFER"))
