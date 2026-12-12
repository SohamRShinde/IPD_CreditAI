"""Group fairness audit (paper, Section V-B).

* Disparate Impact Ratio  = min group approval rate / max group approval rate  (flag < 0.80)
* Demographic Parity Diff = max |approval-rate gap| between groups               (flag > 0.10)
* Equal-opportunity gap   = max gap in approval rate among applicants who repaid (reported, not gated)

Protected attributes are only ever used here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def audit_attribute(approved: np.ndarray, groups: np.ndarray, y: np.ndarray | None, dir_threshold: float,
                    dpd_threshold: float) -> dict:
    df = pd.DataFrame({"approved": approved.astype(float), "group": groups})
    if y is not None:
        df["y"] = y
    rows = []
    for g, sub in df.groupby("group", sort=True):
        r = {"group": str(g), "n": int(len(sub)), "approval_rate": round(float(sub["approved"].mean()), 4)}
        if y is not None:
            good = sub[sub["y"] == 0]
            r["approval_rate_repaid"] = round(float(good["approved"].mean()), 4) if len(good) else None
            r["default_rate"] = round(float(sub["y"].mean()), 4)
        rows.append(r)
    rates = np.array([r["approval_rate"] for r in rows])
    dir_ = float(rates.min() / rates.max()) if rates.max() > 0 else 1.0
    dpd = float(rates.max() - rates.min())
    out = {
        "groups": rows,
        "disparate_impact_ratio": round(dir_, 4),
        "demographic_parity_difference": round(dpd, 4),
        "dir_flag": dir_ < dir_threshold,
        "dpd_flag": dpd > dpd_threshold,
    }
    if y is not None:
        eo = [r["approval_rate_repaid"] for r in rows if r.get("approval_rate_repaid") is not None]
        out["equal_opportunity_gap"] = round(float(max(eo) - min(eo)), 4) if eo else None
    out["flagged"] = bool(out["dir_flag"] or out["dpd_flag"])
    return out


def run_audit(approved: np.ndarray, protected: pd.DataFrame, y: np.ndarray | None, cfg: dict) -> dict:
    f = cfg["fairness"]
    attrs = {c: audit_attribute(approved, protected[c].to_numpy(), y, f["dir_threshold"], f["dpd_threshold"])
             for c in protected.columns}
    return {
        "thresholds": {"dir": f["dir_threshold"], "dpd": f["dpd_threshold"]},
        "overall_approval_rate": round(float(np.mean(approved)), 4),
        "attributes": attrs,
        "flagged": any(a["flagged"] for a in attrs.values()),
    }
