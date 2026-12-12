"""Feature engineering and tabular preprocessing (paper, Section III-B)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..schema import (
    CAPPED_FEATURES,
    CATEGORICAL_FEATURES,
    CATEGORIES,
    EXT_SOURCES,
    NUMERIC_FEATURES,
    age_band,
)

PENSIONER_SENTINEL = 365243  # Home Credit encodes "no employment" with this DAYS_EMPLOYED value


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw Home Credit-style columns -> engineered feature frame (NaN preserved)."""
    out = pd.DataFrame(index=raw.index)
    out["AGE_YEARS"] = -raw["DAYS_BIRTH"] / 365.25
    sentinel = raw["DAYS_EMPLOYED"] == PENSIONER_SENTINEL
    out["EMPLOYMENT_YEARS"] = np.where(sentinel, np.nan, -raw["DAYS_EMPLOYED"] / 365.25)
    out["IS_PENSIONER_ANOMALY"] = sentinel.astype(int)
    out["AMT_INCOME_TOTAL"] = raw["AMT_INCOME_TOTAL"].astype(float)
    out["AMT_CREDIT"] = raw["AMT_CREDIT"].astype(float)
    out["AMT_ANNUITY"] = raw["AMT_ANNUITY"].astype(float)
    out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT"] / out["AMT_INCOME_TOTAL"]
    out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / out["AMT_INCOME_TOTAL"]
    out["GOODS_CREDIT_RATIO"] = raw["AMT_GOODS_PRICE"] / raw["AMT_CREDIT"]
    out["CREDIT_TERM_MONTHS"] = raw["CNT_PAYMENT"].astype(float)
    ext = raw[EXT_SOURCES].astype(float)
    for c in EXT_SOURCES:
        out[c] = ext[c]
    out["EXT_MEAN"] = ext.mean(axis=1, skipna=True)
    out["EXT_STD"] = ext.std(axis=1, ddof=0, skipna=True)
    out["EXT_MISSING"] = ext.isna().sum(axis=1).astype(float)
    out["CNT_CHILDREN"] = raw["CNT_CHILDREN"].astype(float)
    out["REGION_RATING_CLIENT"] = raw["REGION_RATING_CLIENT"].astype(float)
    for c in CATEGORICAL_FEATURES:
        out[c] = raw[c].astype(str)
    return out


def protected_attributes(raw: pd.DataFrame) -> pd.DataFrame:
    """Attributes used only by the fairness audit; never passed to a model."""
    age = -raw["DAYS_BIRTH"] / 365.25
    return pd.DataFrame({"CODE_GENDER": raw["CODE_GENDER"].values, "AGE_BAND": [age_band(a) for a in age]},
                        index=raw.index)


@dataclass
class TabularPreprocessor:
    """Caps extreme values, imputes for linear/graph models and one-hot encodes categoricals.

    Gradient-boosted models receive NaN as-is (both libraries learn a default
    direction for missing values); the scorecard uses WoE bins with an explicit
    missing bin; GraphSAGE and the PCA fallback use the dense, standardised view.
    """

    caps: dict[str, tuple[float, float]] = field(default_factory=dict)
    medians: dict[str, float] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)

    def fit(self, feats: pd.DataFrame) -> TabularPreprocessor:
        for c in CAPPED_FEATURES:
            lo, hi = np.nanpercentile(feats[c], [1, 99])
            self.caps[c] = (float(lo), float(hi))
        capped = self._cap(feats)
        for c in NUMERIC_FEATURES:
            self.medians[c] = float(np.nanmedian(capped[c]))
        imputed = capped[NUMERIC_FEATURES].fillna(self.medians)
        for c in NUMERIC_FEATURES:
            self.means[c] = float(imputed[c].mean())
            self.stds[c] = float(imputed[c].std() or 1.0)
        return self

    def _cap(self, feats: pd.DataFrame) -> pd.DataFrame:
        out = feats.copy()
        for c, (lo, hi) in self.caps.items():
            out[c] = out[c].clip(lo, hi)
        return out

    @staticmethod
    def one_hot(feats: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for c, levels in CATEGORIES.items():
            for level, slug in levels.items():
                cols[f"{c}__{slug}"] = (feats[c] == level).astype(float).to_numpy()
        return pd.DataFrame(cols, index=feats.index)

    def gbm_columns(self) -> list[str]:
        return NUMERIC_FEATURES + [f"{c}__{s}" for c, lv in CATEGORIES.items() for s in lv.values()]

    def transform_gbm(self, feats: pd.DataFrame) -> pd.DataFrame:
        capped = self._cap(feats)
        return pd.concat([capped[NUMERIC_FEATURES].astype(float), self.one_hot(feats)], axis=1)

    def transform_dense(self, feats: pd.DataFrame) -> np.ndarray:
        capped = self._cap(feats)[NUMERIC_FEATURES].fillna(self.medians)
        z = (capped - pd.Series(self.means)) / pd.Series(self.stds)
        return np.hstack([z.to_numpy(dtype=np.float32), self.one_hot(feats).to_numpy(dtype=np.float32)])
