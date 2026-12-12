import numpy as np
import pandas as pd
import pytest

from creditai_ml.config import load_config
from creditai_ml.evaluation import metrics as M
from creditai_ml.fairness.audit import audit_attribute, run_audit
from creditai_ml.risk import engine as R

CFG = load_config()


def test_expected_loss_formula():
    assert R.expected_loss(0.05, 0.45, 200_000) == pytest.approx(4500)


def test_emi_formula_matches_paper_eq6():
    # P = 5,00,000, 12% p.a., 36 months -> 16,607.15
    assert R.emi(500_000, 0.12, 36) == pytest.approx(16607.15, abs=0.05)
    assert R.emi(120_000, 0.0, 12) == pytest.approx(10_000)


def test_rate_is_monotonic_in_pd_and_clipped():
    rates = [R.risk_based_rate(p, CFG["risk"]) for p in (0.001, 0.02, 0.08, 0.2, 0.6)]
    assert rates == sorted(rates)
    assert rates[0] >= CFG["risk"]["min_rate"] and rates[-1] <= CFG["risk"]["max_rate"]


def test_policy_hard_rules_override_pd():
    d, rules = R.decide(0.01, age=30, annuity_income=0.9, policy=CFG["policy"])
    assert d == "DECLINE" and not next(r for r in rules if r["rule"] == "FOIR")["passed"]
    assert R.decide(0.01, 30, 0.2, CFG["policy"])[0] == "APPROVE"
    assert R.decide(0.12, 30, 0.2, CFG["policy"])[0] == "REFER"
    assert R.decide(0.40, 30, 0.2, CFG["policy"])[0] == "DECLINE"


def test_score_points_anchor():
    # base score 600 at odds 50:1, PDO 20
    assert R.score_points(1 / 51) == 600
    assert R.score_points(1 / 101) == pytest.approx(620, abs=1)


def test_metrics_on_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    perfect = M.summary(y, y * 0.9 + 0.05)
    assert perfect["auc"] == 1.0 and perfect["ks"] == pytest.approx(1.0)
    rand = M.summary(y, rng.random(4000))
    assert abs(rand["auc"] - 0.5) < 0.05
    assert rand["gini"] == pytest.approx(2 * rand["auc"] - 1, abs=2e-4)  # both rounded to 4 dp


def test_psi_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 20000)
    assert M.psi(a, a) < 1e-9
    assert M.psi(a, a + 0.5) > 0.1


def test_ks_curve_is_monotonic_cdf():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 3000)
    p = np.clip(y * 0.3 + rng.random(3000) * 0.7, 0, 1)
    curve = M.ks_curve(y, p)
    assert curve[0]["bad"] == 0 and curve[-1]["bad"] == 1 and curve[-1]["good"] == 1
    assert all(b["bad"] >= a["bad"] for a, b in zip(curve, curve[1:], strict=False))


def test_fairness_four_fifths_rule():
    approved = np.array([1] * 80 + [0] * 20 + [1] * 50 + [0] * 50)
    groups = np.array(["A"] * 100 + ["B"] * 100)
    out = audit_attribute(approved, groups, None, 0.8, 0.1)
    assert out["disparate_impact_ratio"] == pytest.approx(0.625)
    assert out["demographic_parity_difference"] == pytest.approx(0.30)
    assert out["flagged"]


def test_run_audit_passes_balanced_groups():
    approved = np.tile([1, 0], 100)
    prot = pd.DataFrame({"CODE_GENDER": np.repeat(["F", "M"], 100)})
    res = run_audit(approved, prot, None, CFG)
    assert not res["flagged"]
