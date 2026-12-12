"""SHAP contribution grouping and plain-language reason codes (paper, Section V-A).

Ensemble TreeSHAP values are additive in log-odds, so contributions of related
columns (the 16 embedding dimensions, the one-hot levels of a category) can be
summed into a single, explainable driver without losing exactness.
"""

from __future__ import annotations

import numpy as np

from ..schema import EMBEDDING_PREFIX, FEATURE_LABELS

# group key -> (reason code, label, member columns prefix/exact names)
GROUPS: list[tuple[str, str, str, list[str]]] = [
    ("bureau", "R01", "Bureau score level", ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_MEAN"]),
    ("affordability", "R02", "Repayment affordability", ["ANNUITY_INCOME_RATIO", "AMT_ANNUITY"]),
    ("leverage", "R03", "Loan size vs income", ["CREDIT_INCOME_RATIO", "AMT_CREDIT", "GOODS_CREDIT_RATIO"]),
    ("employment", "R04", "Employment history", ["EMPLOYMENT_YEARS", "IS_PENSIONER_ANOMALY", "NAME_INCOME_TYPE__"]),
    ("age", "R05", "Age / length of history", ["AGE_YEARS"]),
    ("bureau_dispersion", "R06", "Bureau score consistency", ["EXT_STD"]),
    ("graph", "R07", "Linked applicants", [EMBEDDING_PREFIX]),
    ("thin_file", "R08", "Bureau coverage", ["EXT_MISSING"]),
    ("education", "R09", "Education", ["NAME_EDUCATION_TYPE__"]),
    ("region", "R10", "Region rating", ["REGION_RATING_CLIENT"]),
    ("household", "R11", "Household profile", ["NAME_FAMILY_STATUS__", "CNT_CHILDREN"]),
    ("income", "R12", "Income level", ["AMT_INCOME_TOTAL"]),
    ("term", "R13", "Loan tenure", ["CREDIT_TERM_MONTHS"]),
]


def column_groups(columns: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for key, _, _, members in GROUPS:
        idx = [i for i, c in enumerate(columns) if any(c == m or (m.endswith("_") and c.startswith(m)) for m in members)]
        if idx:
            out[key] = idx
    return out


GROUP_META = {k: {"code": code, "label": label} for k, code, label, _ in GROUPS}


def _fmt_pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


def reason_text(group: str, adverse: bool, f: dict, graph: dict | None) -> str:
    g = lambda k: f.get(k)  # noqa: E731
    if group == "bureau":
        m = g("EXT_MEAN")
        return (f"Low external bureau scores (average {m:.2f})" if adverse else f"Strong external bureau scores (average {m:.2f})") \
            if m is not None and not np.isnan(m) else "No external bureau scores available"
    if group == "affordability":
        return (f"High repayment burden: annual repayments are {_fmt_pct(g('ANNUITY_INCOME_RATIO'))} of income" if adverse
                else f"Affordable repayments ({_fmt_pct(g('ANNUITY_INCOME_RATIO'))} of income)")
    if group == "leverage":
        r = g("CREDIT_INCOME_RATIO")
        return f"Loan is large relative to income ({r:.2f}x annual income)" if adverse else f"Loan is modest relative to income ({r:.2f}x)"
    if group == "employment":
        e = g("EMPLOYMENT_YEARS")
        if e is None or np.isnan(e):
            return "No current employment record" if adverse else "Stable pension income"
        return f"Short employment tenure ({e:.1f} years)" if adverse else f"Established employment ({e:.1f} years)"
    if group == "age":
        a = g("AGE_YEARS")
        if adverse:
            return f"Short credit history expected at age {a:.0f}" if a < 30 else f"Age profile associated with higher default ({a:.0f})"
        return f"Age profile associated with lower default ({a:.0f})"
    if group == "bureau_dispersion":
        return "Bureau scores disagree with each other" if adverse else "Bureau scores are consistent"
    if group == "graph":
        if graph and graph.get("defaulted_neighbours"):
            n = graph["defaulted_neighbours"]
            return f"Shares identifiers with {n} applicant{'s' if n != 1 else ''} who defaulted" if adverse \
                else "Linked applicants mostly repaid"
        if graph and graph.get("neighbour_count"):
            return "Unusual pattern of shared identifiers with other applicants" if adverse else "Linked applicants have a clean record"
        return "No linked applicants to corroborate identity" if adverse else "No adverse links to other applicants"
    if group == "thin_file":
        k = int(g("EXT_MISSING") or 0)
        return f"Thin credit file: {k} of 3 bureau scores unavailable" if adverse else "Full bureau coverage"
    if group == "education":
        return "Education level associated with higher default" if adverse else "Education level associated with lower default"
    if group == "region":
        return f"Region risk rating {int(g('REGION_RATING_CLIENT') or 0)}" if adverse else "Lower-risk region"
    if group == "household":
        return "Household profile associated with higher default" if adverse else "Household profile associated with lower default"
    if group == "income":
        return "Low declared income" if adverse else "Higher declared income"
    if group == "term":
        return "Long loan tenure" if adverse else "Short loan tenure"
    return FEATURE_LABELS.get(group, group)


def explain(phi: np.ndarray, base: float, columns: list[str], feature_values: dict, graph: dict | None,
            top_k: int = 4) -> dict:
    """phi: SHAP contributions for one row (log-odds, raw ensemble)."""
    groups = column_groups(columns)
    contribs = []
    for key, idx in groups.items():
        val = float(phi[idx].sum())
        detail = [{"feature": columns[i], "label": FEATURE_LABELS.get(columns[i], columns[i]),
                   "value": float(phi[i])} for i in idx if abs(phi[i]) > 1e-4]
        contribs.append({"group": key, **GROUP_META[key], "value": round(val, 4),
                         "features": sorted(detail, key=lambda d: -abs(d["value"]))[:6]})
    contribs.sort(key=lambda c: -abs(c["value"]))
    adverse = [c for c in contribs if c["value"] > 0.02][:top_k]
    favourable = [c for c in contribs if c["value"] < -0.02][:2]
    reasons = [{"code": c["code"], "group": c["group"], "impact": c["value"], "adverse": True,
                "text": reason_text(c["group"], True, feature_values, graph)} for c in adverse]
    reasons += [{"code": c["code"], "group": c["group"], "impact": c["value"], "adverse": False,
                 "text": reason_text(c["group"], False, feature_values, graph)} for c in favourable]
    return {"base_value": round(float(base), 4), "output_value": round(float(base + phi.sum()), 4),
            "contributions": contribs, "reasons": reasons}


def global_importance(phi: np.ndarray, columns: list[str]) -> dict:
    mean_abs = np.abs(phi).mean(0)
    by_feature = sorted(
        [{"feature": c, "label": FEATURE_LABELS.get(c, c), "mean_abs_shap": round(float(v), 5)} for c, v in zip(columns, mean_abs, strict=True)],
        key=lambda r: -r["mean_abs_shap"],
    )
    groups = column_groups(columns)
    by_group = sorted(
        [{"group": k, **GROUP_META[k], "mean_abs_shap": round(float(np.abs(phi[:, idx].sum(1)).mean()), 5)}
         for k, idx in groups.items()],
        key=lambda r: -r["mean_abs_shap"],
    )
    return {"by_feature": by_feature[:25], "by_group": by_group}
