import numpy as np
import pandas as pd
import pytest

from creditai_ml.data.synthetic import annuity_from, generate_applicants
from creditai_ml.features.engineering import TabularPreprocessor, build_features
from creditai_ml.features.woe import MISSING, WoEBinner
from creditai_ml.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@pytest.fixture(scope="module")
def df():
    return generate_applicants(n=6000, seed=1)


def test_generator_hits_target_default_rate(df):
    assert abs(df["TARGET"].mean() - 0.085) < 0.015
    assert df["SK_ID_CURR"].is_unique


def test_rings_default_more_than_population(df):
    ring = df["_GT_RING_ID"] >= 0
    assert ring.sum() > 50
    assert df.loc[ring, "TARGET"].mean() > 2 * df.loc[~ring, "TARGET"].mean()


def test_annuity_matches_emi_formula():
    # 1,00,000 at 14% over 12 months -> EMI 8,978.71 -> annual 1,07,745
    assert annuity_from(np.array([100000]), np.array([12]))[0] == pytest.approx(107745, abs=2)


def test_feature_engineering_handles_pensioner_sentinel(df):
    feats = build_features(df)
    pens = df["DAYS_EMPLOYED"] == 365243
    assert feats.loc[pens, "EMPLOYMENT_YEARS"].isna().all()
    assert (feats.loc[pens, "IS_PENSIONER_ANOMALY"] == 1).all()
    assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) <= set(feats.columns)


def test_preprocessor_caps_and_standardises(df):
    feats = build_features(df)
    pre = TabularPreprocessor().fit(feats)
    dense = pre.transform_dense(feats)
    assert not np.isnan(dense).any()
    lo, hi = pre.caps["AMT_INCOME_TOTAL"]
    assert pre.transform_gbm(feats)["AMT_INCOME_TOTAL"].between(lo, hi).all()
    # GBM view keeps NaN so the trees can learn a default direction
    assert pre.transform_gbm(feats)["EXT_SOURCE_1"].isna().any()


def test_woe_bins_are_monotonic_and_large_enough(df):
    feats = build_features(df)
    b = WoEBinner(initial_bins=20, min_bin_share=0.05).fit(
        feats[["EXT_MEAN", "ANNUITY_INCOME_RATIO", "NAME_EDUCATION_TYPE"]], df["TARGET"].to_numpy(), ["NAME_EDUCATION_TYPE"])
    for name in ("EXT_MEAN", "ANNUITY_INCOME_RATIO"):
        fb = b.features[name]
        rates = [x["event_rate"] for x in fb.bins if x["label"] != MISSING]
        diffs = np.diff(rates) * fb.direction
        assert (diffs >= -1e-9).all(), f"{name} not monotonic: {rates}"
        assert all(x["share"] >= 0.05 for x in fb.bins if x["label"] != MISSING)
    # higher bureau score -> lower default -> direction negative, highest IV
    assert b.features["EXT_MEAN"].direction == -1
    assert b.iv_table()[0]["feature"] == "EXT_MEAN"


def test_woe_transform_unseen_category_maps_to_other_bin(df):
    feats = build_features(df)
    b = WoEBinner().fit(feats[["NAME_FAMILY_STATUS"]], df["TARGET"].to_numpy(), ["NAME_FAMILY_STATUS"])
    out = b.transform(pd.DataFrame({"NAME_FAMILY_STATUS": ["Married", "Martian"]}))
    assert out.iloc[1, 0] == pytest.approx(b.features["NAME_FAMILY_STATUS"].woe_map.get("Other", 0.0))
