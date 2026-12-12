"""WoE logistic-regression scorecard with points allocation.

Score = Offset + Factor * ln(odds_good), Factor = PDO / ln 2,
Offset = BaseScore - Factor * ln(BaseOdds).

Because logit(PD) = a + sum_j b_j * WoE_j, the points for bin i of variable j are
    points_ij = -(b_j * WoE_ij + a / k) * Factor + Offset / k
where k is the number of variables, so a decision can be audited as the sum of
points per variable and "points lost" relative to each variable's best bin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .. import schema
from ..features.woe import WoEBinner


@dataclass
class Scorecard:
    features: list[str]
    pdo: float = 20
    base_score: float = 600
    base_odds: float = 50
    C: float = 1.0
    model: LogisticRegression | None = None
    points: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * math.log(self.base_odds)

    def fit(self, woe: pd.DataFrame, y: np.ndarray, binner: WoEBinner) -> Scorecard:
        # C=1.0 is the library default; passing it explicitly is deprecated in recent scikit-learn
        self.model = LogisticRegression(max_iter=2000) if self.C == 1.0 else LogisticRegression(C=self.C, max_iter=2000)
        self.model.fit(woe[self.features].to_numpy(), y)
        a = float(self.model.intercept_[0])
        k = len(self.features)
        for j, f in enumerate(self.features):
            b = float(self.model.coef_[0][j])
            self.points[f] = {
                lab: round(-(b * w + a / k) * self.factor + self.offset / k, 1)
                for lab, w in binner.features[f].woe_map.items()
            }
        return self

    def predict_proba(self, woe: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(woe[self.features].to_numpy())[:, 1]

    def score_from_pd(self, pd_: np.ndarray) -> np.ndarray:
        pd_ = np.clip(pd_, 1e-6, 1 - 1e-6)
        return self.offset + self.factor * np.log((1 - pd_) / pd_)

    def table(self, binner: WoEBinner) -> list[dict]:
        assert self.model is not None
        rows = []
        for j, f in enumerate(self.features):
            fb = binner.features[f]
            best = max(self.points[f].values())
            for b in fb.bins:
                pts = self.points[f].get(b["label"], 0.0)
                rows.append(
                    {
                        "feature": f,
                        "label": schema.FEATURE_LABELS.get(f, f),
                        "bin": b["label"],
                        "woe": b["woe"],
                        "event_rate": b["event_rate"],
                        "share": b["share"],
                        "points": pts,
                        "points_lost": round(best - pts, 1),
                        "coefficient": round(float(self.model.coef_[0][j]), 4),
                    }
                )
        return rows

    def explain_row(self, binner: WoEBinner, feats_row: pd.DataFrame) -> list[dict]:
        out = []
        for f in self.features:
            lab = binner.features[f].labels_for(feats_row[f])[0]
            pts = self.points[f].get(lab, 0.0)
            best = max(self.points[f].values())
            out.append({"feature": f, "bin": lab, "points": pts, "points_lost": round(best - pts, 1)})
        return sorted(out, key=lambda r: -r["points_lost"])
