"""Synthetic applicant generator in the Home Credit Default Risk schema.

Why synthetic: the public Home Credit tables contain no applicant-to-applicant
links, so the value of graph features cannot be measured on them (see the
paper's Discussion). This generator produces the same application columns plus
salted identifier hashes, and plants two relational risk mechanisms:

* households - applicants sharing an address (and sometimes a phone or device)
  share a latent risk effect, so repayment outcomes are correlated;
* fraud rings - small groups that reuse one or two devices and phone numbers,
  present clean-looking bureau profiles, and default at a much higher rate.

Ground-truth columns are prefixed with ``_GT_`` and are only used to report
segment metrics. They are never model inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..schema import CATEGORIES

REFERENCE_RATE = 0.14  # annual rate used to derive AMT_ANNUITY from credit and tenure


def annuity_from(credit, term_months, annual_rate: float = REFERENCE_RATE):
    r = annual_rate / 12.0
    n = np.asarray(term_months, dtype=float)
    emi = np.asarray(credit, dtype=float) * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return np.round(emi * 12.0, 0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _solve_intercept(z: np.ndarray, target_rate: float) -> float:
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(z + mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _tokens(prefix: str, ids: np.ndarray) -> np.ndarray:
    return np.array([f"{prefix}-{i:08x}" for i in ids], dtype=object)


def generate_applicants(n: int = 60_000, seed: int = 42, default_rate: float = 0.085) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)

    # ---------------------------------------------------------------- demographics
    gender = np.where(rng.random(n) < 0.66, "F", "M")
    age = np.clip(rng.normal(41.5, 11.5, n), 21, 69)
    p_pensioner = np.clip((age - 52) / 12, 0, 0.85)
    income_type = np.where(
        rng.random(n) < p_pensioner,
        "Pensioner",
        rng.choice(["Working", "Commercial associate", "State servant"], n, p=[0.64, 0.27, 0.09]),
    )
    pensioner = income_type == "Pensioner"
    employment = np.where(pensioner, np.nan, np.minimum(rng.exponential(6.0, n), age - 18))
    education = rng.choice(list(CATEGORIES["NAME_EDUCATION_TYPE"]), n, p=[0.71, 0.245, 0.033, 0.012])
    family = rng.choice(list(CATEGORIES["NAME_FAMILY_STATUS"]), n, p=[0.64, 0.15, 0.10, 0.06, 0.05])
    children = np.minimum(rng.poisson(0.45, n), 5)
    region = rng.choice([1, 2, 3], n, p=[0.11, 0.74, 0.15])

    # ---------------------------------------------------------------- amounts (INR)
    edu_mult = np.select(
        [education == "Higher education", education == "Lower secondary"], [1.35, 0.8], 1.0
    )
    income = np.exp(rng.normal(np.log(360_000), 0.55, n)) * edu_mult * np.where(pensioner, 0.7, 1.0)
    income = np.round(np.clip(income, 96_000, 6_000_000), -3)
    term = rng.choice([12, 18, 24, 36, 48, 60], n, p=[0.10, 0.08, 0.20, 0.30, 0.18, 0.14])
    credit = income * np.exp(rng.normal(np.log(0.6), 0.45, n))
    credit = np.round(np.clip(np.minimum(credit, 1.8 * income), 25_000, 5_000_000), -3)
    annuity = annuity_from(credit, term)
    goods = np.round(credit * rng.uniform(0.82, 1.0, n), -3)

    # ---------------------------------------------------------------- identifiers
    perm = rng.permutation(n * 4)
    address = _tokens("ADR", perm[:n])
    phone = _tokens("PHN", perm[n : 2 * n])
    device = _tokens("DEV", perm[2 * n : 3 * n])
    co_borrower = np.zeros(n, dtype=np.int64)
    sk_id = 100_001 + idx

    q = rng.normal(0, 1, n)  # latent creditworthiness
    hh_effect = np.zeros(n)
    household_id = np.full(n, -1)
    ring_id = np.full(n, -1)

    # households: ~11% of applicants live with 1-3 other applicants
    pool = rng.permutation(n)
    hh_target = int(0.11 * n)
    cursor, hid = 0, 0
    while cursor < hh_target:
        size = int(rng.integers(2, 5))
        members = pool[cursor : cursor + size]
        cursor += size
        household_id[members] = hid
        address[members] = address[members[0]]
        hh_effect[members] = rng.normal(0, 0.8)
        if rng.random() < 0.35:
            phone[members] = phone[members[0]]
        if rng.random() < 0.25:
            device[members[:2]] = device[members[0]]
        if rng.random() < 0.4:
            co_borrower[members[1]] = sk_id[members[0]]
        hid += 1

    # fraud rings: ~1.6% of applicants, drawn from people not in a household
    rest = pool[cursor:]
    ring_target = int(0.016 * n)
    r_cursor, rid = 0, 0
    while r_cursor < ring_target:
        size = int(rng.integers(5, 13))
        members = rest[r_cursor : r_cursor + size]
        r_cursor += size
        ring_id[members] = rid
        ring_devices = _tokens("DEV", rng.integers(5 * n, 6 * n, int(rng.integers(1, 3))))
        ring_phones = _tokens("PHN", rng.integers(6 * n, 7 * n, int(rng.integers(1, 4))))
        device[members] = rng.choice(ring_devices, len(members))
        phone[members] = rng.choice(ring_phones, len(members))
        q[members] += 0.6  # synthetic identities with tidy bureau files
        rid += 1

    # a few co-borrower links between unrelated applicants
    extra = rng.choice(rest[r_cursor:], int(0.01 * n), replace=False)
    partners = rng.choice(n, len(extra), replace=False)
    co_borrower[extra] = sk_id[partners]
    co_borrower[co_borrower == sk_id] = 0

    employer = np.where(pensioner, 0, (rng.zipf(1.6, n) % 9000) + 1)

    # ---------------------------------------------------------------- bureau scores
    age_z = (age - 41.5) / 11.5
    ext1 = _sigmoid(0.9 * q + 0.35 * age_z + rng.normal(0, 0.7, n))
    ext2 = _sigmoid(0.25 + 1.0 * q + rng.normal(0, 0.65, n))
    ext3 = _sigmoid(-0.1 + 0.95 * q + 0.2 * age_z + rng.normal(0, 0.7, n))
    young = age < 26
    ext1[rng.random(n) < np.where(young, 0.7, 0.55)] = np.nan
    ext2[rng.random(n) < 0.003] = np.nan
    ext3[rng.random(n) < np.where(young, 0.3, 0.19)] = np.nan

    # ---------------------------------------------------------------- default process
    ai = annuity / income
    ci = credit / income
    emp_filled = np.nan_to_num(employment, nan=10.0)
    z = (
        -1.15 * q
        + 2.2 * (ai - 0.27)
        + 0.25 * (ci - 0.6)
        + 0.6 * np.maximum(ci - 1.2, 0) * (emp_filled < 2)
        - 0.15 * age_z
        - 0.05 * np.clip(emp_filled, 0, 20)
        + 0.28 * np.isin(education, ["Secondary / secondary special", "Lower secondary"])
        - 0.20 * (education == "Higher education")
        + 0.32 * (region == 3)
        - 0.20 * (region == 1)
        + 0.18 * (gender == "M")
        + 0.15 * np.isin(family, ["Single / not married", "Separated"])
        + 0.10 * children
        + hh_effect
        + 3.0 * (ring_id >= 0)
    )
    b = _solve_intercept(z, default_rate)
    target = (rng.random(n) < _sigmoid(z + b)).astype(int)

    return pd.DataFrame(
        {
            "SK_ID_CURR": sk_id,
            "TARGET": target,
            "CODE_GENDER": gender,
            "DAYS_BIRTH": -(age * 365.25).astype(int),
            "DAYS_EMPLOYED": np.where(pensioner, 365243, -(np.nan_to_num(employment) * 365.25)).astype(int),
            "NAME_INCOME_TYPE": income_type,
            "NAME_EDUCATION_TYPE": education,
            "NAME_FAMILY_STATUS": family,
            "CNT_CHILDREN": children,
            "REGION_RATING_CLIENT": region,
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "AMT_GOODS_PRICE": goods,
            "CNT_PAYMENT": term,
            "EXT_SOURCE_1": np.round(ext1, 6),
            "EXT_SOURCE_2": np.round(ext2, 6),
            "EXT_SOURCE_3": np.round(ext3, 6),
            "DEVICE_ID": device,
            "PHONE_HASH": phone,
            "ADDRESS_HASH": address,
            "CO_BORROWER_ID": co_borrower,
            "EMPLOYER_ID": employer,
            "_GT_HOUSEHOLD_ID": household_id,
            "_GT_RING_ID": ring_id,
        }
    )
