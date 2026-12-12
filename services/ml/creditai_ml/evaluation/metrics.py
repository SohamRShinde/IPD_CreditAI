"""Discrimination, calibration and stability metrics (paper, Section IV-B)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_from_bins(expected_share: list[float], actual_share: list[float]) -> float:
    e = np.clip(np.asarray(expected_share, float), 1e-6, None)
    a = np.clip(np.asarray(actual_share, float), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    auc = float(roc_auc_score(y, p))
    return {
        "auc": round(auc, 4),
        "gini": round(2 * auc - 1, 4),
        "ks": round(ks_statistic(y, p), 4),
        "average_precision": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 5),
        "ece": round(expected_calibration_error(y, p), 5),
        "mean_pd": round(float(p.mean()), 4),
        "observed_rate": round(float(y.mean()), 4),
        "n": int(len(y)),
    }


def bootstrap_auc(y: np.ndarray, p: np.ndarray, n: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"auc_ci_low": round(float(lo), 4), "auc_ci_high": round(float(hi), 4), "bootstrap_samples": len(vals)}


def paired_bootstrap_delta(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n: int = 200, seed: int = 1) -> dict:
    """AUC(b) - AUC(a) with a paired bootstrap CI (same resampled rows for both models)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], p_b[idx]) - roc_auc_score(y[idx], p_a[idx]))
    d = np.asarray(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta_auc": round(float(roc_auc_score(y, p_b) - roc_auc_score(y, p_a)), 4),
            "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "p_value_one_sided": round(float((d <= 0).mean()), 4)}


# --------------------------------------------------------------------------- curves for the console
def roc_points(y: np.ndarray, p: np.ndarray, k: int = 80) -> list[dict]:
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0, 1, k)
    t = np.interp(grid, fpr, tpr)
    return [{"fpr": round(float(a), 4), "tpr": round(float(b), 4)} for a, b in zip(grid, t, strict=True)]


def ks_curve(y: np.ndarray, p: np.ndarray, k: int = 60) -> list[dict]:
    """KS chart: applicants ordered from riskiest to safest; cumulative share of defaulters and repayers.

    Ordering by population (rather than by score value) keeps the curve smooth even when
    isotonic calibration maps many raw scores to the same probability.
    """
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    cb = np.concatenate([[0], np.cumsum(ys == 1)]) / max((ys == 1).sum(), 1)
    cg = np.concatenate([[0], np.cumsum(ys == 0)]) / max((ys == 0).sum(), 1)
    idx = np.linspace(0, len(ys), k).astype(int)
    return [{"q": round(i / len(ys), 4), "bad": round(float(cb[i]), 4), "good": round(float(cg[i]), 4)} for i in idx]


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"bin": b, "predicted": round(float(p[m].mean()), 4), "observed": round(float(y[m].mean()), 4),
                        "n": int(m.sum())})
    return out


def histogram(values: np.ndarray, edges: np.ndarray) -> list[float]:
    h = np.histogram(np.clip(values, edges[0], edges[-1]), edges)[0]
    return [round(float(x), 5) for x in h / max(len(values), 1)]
