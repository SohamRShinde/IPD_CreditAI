"""Monotonic Weight-of-Evidence binning and Information Value (paper, Eqs. 1-2).

WoE_i = ln( (G_i / G) / (B_i / B) )      IV = sum_i (G_i/G - B_i/B) * WoE_i

Numeric variables start from quantile pre-bins; adjacent bins are merged until
the event rate is monotonic in the direction of the overall trend and every bin
holds at least ``min_bin_share`` of the population. Missing values get their
own bin. A 0.5 pseudo-count keeps WoE finite for pure bins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "Missing"
OTHER = "Other"


@dataclass
class FeatureBinning:
    name: str
    kind: str  # "numeric" | "categorical"
    edges: list[float] = field(default_factory=list)  # interior cut points (numeric)
    categories: dict[str, str] = field(default_factory=dict)  # level -> bin label (categorical)
    bins: list[dict] = field(default_factory=list)
    woe_map: dict[str, float] = field(default_factory=dict)
    iv: float = 0.0
    direction: int = 0

    # ------------------------------------------------------------------ apply
    def labels_for(self, values: pd.Series) -> np.ndarray:
        if self.kind == "numeric":
            v = values.to_numpy(dtype=float)
            idx = np.searchsorted(np.asarray(self.edges), v, side="right")
            labels = np.array([self._numeric_label(i) for i in range(len(self.edges) + 1)], dtype=object)
            out = labels[idx]
            out[np.isnan(v)] = MISSING
            return out
        mapped = values.astype(str).map(self.categories).fillna(OTHER)
        return mapped.to_numpy(dtype=object)

    def transform(self, values: pd.Series) -> np.ndarray:
        labels = self.labels_for(values)
        return np.array([self.woe_map.get(lab, 0.0) for lab in labels], dtype=float)

    def _numeric_label(self, i: int) -> str:
        e = self.edges
        if not e:
            return "All"
        if i == 0:
            return f"< {_fmt(e[0])}"
        if i == len(e):
            return f">= {_fmt(e[-1])}"
        return f"[{_fmt(e[i - 1])}, {_fmt(e[i])})"


def _fmt(x: float) -> str:
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.3g}"


def _stats(goods: np.ndarray, bads: np.ndarray, G: float, B: float) -> tuple[np.ndarray, np.ndarray]:
    g = (goods + 0.5) / (G + 0.5)
    b = (bads + 0.5) / (B + 0.5)
    woe = np.log(g / b)
    iv = (g - b) * woe
    return woe, iv


class WoEBinner:
    def __init__(self, initial_bins: int = 20, min_bin_share: float = 0.05):
        self.initial_bins = initial_bins
        self.min_bin_share = min_bin_share
        self.features: dict[str, FeatureBinning] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y: np.ndarray, categorical: list[str]) -> WoEBinner:
        y = np.asarray(y)
        for col in X.columns:
            if col in categorical:
                self.features[col] = self._fit_categorical(col, X[col], y)
            else:
                self.features[col] = self._fit_numeric(col, X[col], y)
        return self

    def _fit_numeric(self, name: str, x: pd.Series, y: np.ndarray) -> FeatureBinning:
        v = x.to_numpy(dtype=float)
        present = ~np.isnan(v)
        vp, yp = v[present], y[present]
        n = len(v)
        qs = np.unique(np.nanquantile(vp, np.linspace(0, 1, self.initial_bins + 1)[1:-1])) if len(vp) else []
        edges = list(qs)

        def counts(edges_):
            idx = np.searchsorted(np.asarray(edges_), vp, side="right")
            k = len(edges_) + 1
            tot = np.bincount(idx, minlength=k).astype(float)
            bad = np.bincount(idx, weights=yp, minlength=k).astype(float)
            return tot, bad

        if len(vp) > 1 and np.std(vp) > 0:
            rank_corr = np.corrcoef(pd.Series(vp).rank().to_numpy(), yp)[0, 1]
            direction = 1 if rank_corr >= 0 else -1
        else:
            direction = 0

        min_count = self.min_bin_share * n
        changed = True
        while changed and edges:
            changed = False
            tot, bad = counts(edges)
            rate = bad / np.maximum(tot, 1)
            # 1) smallest under-populated bin merges with its closer neighbour (by event rate)
            small = np.where(tot < min_count)[0]
            if len(small):
                i = int(small[np.argmin(tot[small])])
                if i == 0:
                    edges.pop(0)
                elif i == len(tot) - 1:
                    edges.pop(-1)
                else:
                    left_gap, right_gap = abs(rate[i] - rate[i - 1]), abs(rate[i] - rate[i + 1])
                    edges.pop(i - 1 if left_gap <= right_gap else i)
                changed = True
                continue
            # 2) monotonicity: merge the first violating adjacent pair
            if direction != 0:
                diffs = np.diff(rate) * direction
                bad_pairs = np.where(diffs < 0)[0]
                if len(bad_pairs):
                    edges.pop(int(bad_pairs[0]))
                    changed = True

        fb = FeatureBinning(name=name, kind="numeric", edges=[float(e) for e in edges], direction=direction)
        labels = fb.labels_for(x)
        self._finalise(fb, labels, y, order=[fb._numeric_label(i) for i in range(len(edges) + 1)] + [MISSING])
        return fb

    def _fit_categorical(self, name: str, x: pd.Series, y: np.ndarray) -> FeatureBinning:
        s = x.astype(str)
        share = s.value_counts(normalize=True)
        mapping = {lvl: (lvl if share[lvl] >= self.min_bin_share else OTHER) for lvl in share.index}
        fb = FeatureBinning(name=name, kind="categorical", categories=mapping)
        labels = fb.labels_for(x)
        order = sorted(set(mapping.values()), key=lambda lab: -float((labels == lab).sum()))
        self._finalise(fb, labels, y, order=order)
        return fb

    @staticmethod
    def _finalise(fb: FeatureBinning, labels: np.ndarray, y: np.ndarray, order: list[str]) -> None:
        G, B = float((y == 0).sum()), float((y == 1).sum())
        rows = []
        for lab in order:
            m = labels == lab
            if not m.any():
                continue
            tot = float(m.sum())
            bad = float(y[m].sum())
            rows.append((lab, tot, bad))
        goods = np.array([t - b for _, t, b in rows])
        bads = np.array([b for _, _, b in rows])
        woe, iv = _stats(goods, bads, G, B)
        n = len(y)
        fb.bins = [
            {
                "label": lab,
                "count": int(t),
                "share": round(t / n, 4),
                "events": int(b),
                "event_rate": round(b / t, 4),
                "woe": round(float(w), 4),
                "iv": round(float(v), 4),
            }
            for (lab, t, b), w, v in zip(rows, woe, iv, strict=True)
        ]
        fb.woe_map = {lab: float(w) for (lab, _, _), w in zip(rows, woe, strict=True)}
        fb.iv = float(iv.sum())

    # ------------------------------------------------------------------ apply
    def transform(self, X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        cols = columns or list(self.features)
        return pd.DataFrame({c: self.features[c].transform(X[c]) for c in cols}, index=X.index)

    def iv_table(self) -> list[dict]:
        return sorted(
            [{"feature": k, "iv": round(f.iv, 4), "bins": len(f.bins), "kind": f.kind} for k, f in self.features.items()],
            key=lambda r: -r["iv"],
        )

    def select(self, min_iv: float) -> list[str]:
        return [k for k, f in self.features.items() if f.iv >= min_iv]

    def report(self) -> dict:
        return {
            k: {"kind": f.kind, "iv": round(f.iv, 4), "direction": f.direction, "bins": f.bins}
            for k, f in self.features.items()
        }
