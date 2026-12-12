"""Isotonic probability calibration (paper, Section III-F)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class IsotonicCalibrator:
    model: IsotonicRegression | None = None

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        self.model = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip", increasing=True)
        self.model.fit(p_raw, y)
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return np.clip(self.model.predict(np.asarray(p_raw, dtype=float)), 1e-4, 1 - 1e-4)

    def mapping(self, n: int = 60) -> list[dict]:
        """Piecewise-constant mapping raw -> calibrated, for the admin console."""
        assert self.model is not None
        xs = np.unique(np.concatenate([self.model.X_thresholds_, np.linspace(0, 1, n)]))
        ys = self.transform(xs)
        step = max(1, len(xs) // 200)
        return [{"raw": round(float(x), 4), "calibrated": round(float(v), 4)} for x, v in zip(xs[::step], ys[::step], strict=True)]
