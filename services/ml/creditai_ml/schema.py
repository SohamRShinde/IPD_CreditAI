"""Column names, category levels and human-readable labels.

Raw columns follow the Home Credit Default Risk naming so the pipeline can be
pointed at the real `application_train.csv` with only the identifier columns
added.
"""

from __future__ import annotations

TARGET = "TARGET"
ID = "SK_ID_CURR"

EXT_SOURCES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

# Relational identifiers used to build the applicant graph. In production these
# are salted hashes; they are never model inputs on their own.
IDENTIFIERS = {
    "device": "DEVICE_ID",
    "phone": "PHONE_HASH",
    "address": "ADDRESS_HASH",
}
CO_BORROWER = "CO_BORROWER_ID"
EDGE_TYPES = ["device", "phone", "address", "coborrower"]

# Category levels -> short slugs (LightGBM / XGBoost reject spaces and JSON chars in names).
CATEGORIES: dict[str, dict[str, str]] = {
    "NAME_INCOME_TYPE": {
        "Working": "working",
        "Commercial associate": "commercial",
        "Pensioner": "pensioner",
        "State servant": "state",
    },
    "NAME_EDUCATION_TYPE": {
        "Secondary / secondary special": "secondary",
        "Higher education": "higher",
        "Incomplete higher": "incomplete_higher",
        "Lower secondary": "lower_secondary",
    },
    "NAME_FAMILY_STATUS": {
        "Married": "married",
        "Single / not married": "single",
        "Civil marriage": "civil",
        "Separated": "separated",
        "Widow": "widow",
    },
}

NUMERIC_FEATURES = [
    "AGE_YEARS",
    "EMPLOYMENT_YEARS",
    "IS_PENSIONER_ANOMALY",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "GOODS_CREDIT_RATIO",
    "CREDIT_TERM_MONTHS",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "EXT_MEAN",
    "EXT_STD",
    "EXT_MISSING",
    "CNT_CHILDREN",
    "REGION_RATING_CLIENT",
]
CATEGORICAL_FEATURES = list(CATEGORIES)

# Values above the 99th percentile are capped (paper, Section III-B).
CAPPED_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "EMPLOYMENT_YEARS",
]

PROTECTED = ["CODE_GENDER", "AGE_BAND"]
AGE_BANDS = [(0, 25, "< 25"), (25, 35, "25-34"), (35, 50, "35-49"), (50, 200, "50+")]

EMBEDDING_PREFIX = "GRAPH_EMB_"

FEATURE_LABELS = {
    "AGE_YEARS": "Age (years)",
    "EMPLOYMENT_YEARS": "Employment tenure (years)",
    "IS_PENSIONER_ANOMALY": "Pensioner (no employment record)",
    "AMT_INCOME_TOTAL": "Annual income",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Annual repayment",
    "CREDIT_INCOME_RATIO": "Credit / income",
    "ANNUITY_INCOME_RATIO": "Annuity / income",
    "GOODS_CREDIT_RATIO": "Goods price / credit",
    "CREDIT_TERM_MONTHS": "Loan tenure (months)",
    "EXT_SOURCE_1": "Bureau score 1",
    "EXT_SOURCE_2": "Bureau score 2",
    "EXT_SOURCE_3": "Bureau score 3",
    "EXT_MEAN": "Bureau score mean",
    "EXT_STD": "Bureau score dispersion",
    "EXT_MISSING": "Missing bureau scores",
    "CNT_CHILDREN": "Children",
    "REGION_RATING_CLIENT": "Region rating",
    "NAME_INCOME_TYPE": "Income type",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_FAMILY_STATUS": "Family status",
}


def age_band(age: float) -> str:
    for lo, hi, label in AGE_BANDS:
        if lo <= age < hi:
            return label
    return AGE_BANDS[-1][2]
