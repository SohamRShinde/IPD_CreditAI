"""Real-time scoring of a single application against a trained run."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import load_config
from .data.synthetic import annuity_from
from .explain.reasons import explain
from .features.engineering import PENSIONER_SENTINEL, build_features
from .graph.build import lookup_neighbours
from .graph.sage import SAGEInference, degree_vector, node_inputs
from .models.boosting import BoostedEnsemble
from .risk import engine as risk
from .schema import CATEGORIES, EMBEDDING_PREFIX, FEATURE_LABELS, age_band

INCOME_TYPES = list(CATEGORIES["NAME_INCOME_TYPE"])
EDUCATION = list(CATEGORIES["NAME_EDUCATION_TYPE"])
FAMILY = list(CATEGORIES["NAME_FAMILY_STATUS"])


def raw_from_payload(p: dict) -> pd.DataFrame:
    age = float(p["age_years"])
    emp = p.get("employment_years")
    pensioner_no_job = emp is None
    credit = float(p["credit_amount"])
    term = int(p["term_months"])
    return pd.DataFrame([{
        "SK_ID_CURR": int(p.get("applicant_id") or 0),
        "CODE_GENDER": p.get("gender", "F"),
        "DAYS_BIRTH": -int(age * 365.25),
        "DAYS_EMPLOYED": PENSIONER_SENTINEL if pensioner_no_job else -int(float(emp) * 365.25),
        "NAME_INCOME_TYPE": p["income_type"],
        "NAME_EDUCATION_TYPE": p["education"],
        "NAME_FAMILY_STATUS": p["family_status"],
        "CNT_CHILDREN": int(p.get("children", 0)),
        "REGION_RATING_CLIENT": int(p.get("region_rating", 2)),
        "AMT_INCOME_TOTAL": float(p["income_annual"]),
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": float(annuity_from(credit, term)),
        "AMT_GOODS_PRICE": float(p.get("goods_price") or credit * 0.9),
        "CNT_PAYMENT": term,
        "EXT_SOURCE_1": _nan(p.get("ext_source_1")),
        "EXT_SOURCE_2": _nan(p.get("ext_source_2")),
        "EXT_SOURCE_3": _nan(p.get("ext_source_3")),
    }])


def payload_from_raw(row: pd.Series) -> dict:
    def opt(v):
        return None if pd.isna(v) else round(float(v), 6)

    emp = None if row["DAYS_EMPLOYED"] == PENSIONER_SENTINEL else round(-row["DAYS_EMPLOYED"] / 365.25, 2)
    return {
        "applicant_id": int(row["SK_ID_CURR"]),
        "gender": row["CODE_GENDER"],
        "age_years": round(-row["DAYS_BIRTH"] / 365.25, 2),
        "employment_years": emp,
        "income_type": row["NAME_INCOME_TYPE"],
        "education": row["NAME_EDUCATION_TYPE"],
        "family_status": row["NAME_FAMILY_STATUS"],
        "children": int(row["CNT_CHILDREN"]),
        "region_rating": int(row["REGION_RATING_CLIENT"]),
        "income_annual": float(row["AMT_INCOME_TOTAL"]),
        "credit_amount": float(row["AMT_CREDIT"]),
        "goods_price": float(row["AMT_GOODS_PRICE"]),
        "term_months": int(row["CNT_PAYMENT"]),
        "ext_source_1": opt(row["EXT_SOURCE_1"]),
        "ext_source_2": opt(row["EXT_SOURCE_2"]),
        "ext_source_3": opt(row["EXT_SOURCE_3"]),
        "device_id": row.get("DEVICE_ID"),
        "phone_hash": row.get("PHONE_HASH"),
        "address_hash": row.get("ADDRESS_HASH"),
        "co_borrower_id": int(row["CO_BORROWER_ID"]) if row.get("CO_BORROWER_ID") else None,
    }


def _nan(v):
    return np.nan if v is None else float(v)


class Predictor:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_id = self.run_dir.name
        self.cfg = load_config(self.run_dir / "config.toml")
        self.cfg.update(json.loads((self.run_dir / "config.json").read_text()))
        bundle = joblib.load(self.run_dir / "preprocess.joblib")
        self.pre, self.binner, self.scorecard, self.cal = bundle["pre"], bundle["binner"], bundle["scorecard"], bundle["calibrator"]
        self.ens = BoostedEnsemble.load(self.run_dir, "final")
        self.graph = joblib.load(self.run_dir / "graph.joblib")
        self.known = np.load(self.run_dir / "known_outcomes.npy")
        self.manifest = json.loads((self.run_dir / "manifest.json").read_text())
        self.method = self.manifest["graph_method"]
        self.sage = SAGEInference.load(self.run_dir / "sage.npz") if self.method == "graphsage" else None
        self.pca = joblib.load(self.run_dir / "pca.joblib") if self.method == "pca" else None
        self.emb_cols = [c for c in self.ens.columns if c.startswith(EMBEDDING_PREFIX)]

    # ------------------------------------------------------------------ graph
    def neighbourhood(self, payload: dict) -> dict[int, set[str]]:
        ids = {"device": payload.get("device_id"), "phone": payload.get("phone_hash"),
               "address": payload.get("address_hash")}
        return lookup_neighbours(self.graph, ids, payload.get("co_borrower_id"), payload.get("applicant_id"))

    def _graph_summary(self, nb: dict[int, set[str]]) -> dict:
        items = []
        for idx, types in nb.items():
            k = int(self.known[idx])
            items.append({"applicant_id": int(self.graph.node_ids[idx]), "via": sorted(types),
                          "outcome": {1: "defaulted", 0: "repaid", -1: "unknown"}[k]})
        items.sort(key=lambda r: ({"defaulted": 0, "repaid": 1, "unknown": 2}[r["outcome"]], r["applicant_id"]))
        return {
            "method": self.method,
            "neighbour_count": len(items),
            "defaulted_neighbours": sum(1 for r in items if r["outcome"] == "defaulted"),
            "repaid_neighbours": sum(1 for r in items if r["outcome"] == "repaid"),
            "by_type": {t: sum(1 for r in items if t in r["via"]) for t in ("device", "phone", "address", "coborrower")},
            "neighbours": items[:25],
            "used_in_score": self.method == "graphsage",
        }

    # ------------------------------------------------------------------ score
    def score(self, payload: dict) -> dict:
        t0 = time.perf_counter()
        raw = raw_from_payload(payload)
        feats = build_features(raw)
        nb = self.neighbourhood(payload)
        dense = self.pre.transform_dense(feats)
        if self.sage is not None:
            x_self, _ = node_inputs(dense, degree_vector(nb))
            emb = self.sage.embed_new(x_self[0], list(nb))[None, :]
        else:
            emb = self.pca.transform(dense)
        X = pd.concat([self.pre.transform_gbm(feats), pd.DataFrame(emb, columns=self.emb_cols)], axis=1)
        margin = float(self.ens.margin(X)[0])
        p_raw = 1 / (1 + np.exp(-margin))
        pd_ = float(self.cal.transform(np.array([p_raw]))[0])
        comps = {k: round(float(v[0]), 6) for k, v in self.ens.component_proba(X).items()}
        phi, base = self.ens.shap_values(X)

        fv = {c: (None if pd.isna(v) else float(v)) for c, v in feats.iloc[0].items() if not isinstance(v, str)}
        graph = self._graph_summary(nb)
        expl = explain(phi[0], float(base[0]), self.ens.columns, fv, graph)

        age = fv["AGE_YEARS"]
        ai = fv["ANNUITY_INCOME_RATIO"]
        decision, rules = risk.decide(pd_, age, ai, self.cfg["policy"])
        pricing = risk.price(pd_, float(payload["credit_amount"]), int(payload["term_months"]), self.cfg)

        woe = self.binner.transform(feats, self.scorecard.features)
        sc_pd = float(self.scorecard.predict_proba(woe)[0])
        sc_points = self.scorecard.explain_row(self.binner, feats)

        return {
            "model_version": self.run_id,
            "graph_method": self.method,
            "pd": round(pd_, 6),
            "pd_raw": round(float(p_raw), 6),
            "components": comps,
            "score": risk.score_points(pd_, self.scorecard.pdo, self.scorecard.base_score, self.scorecard.base_odds),
            "grade": risk.grade(pd_),
            "decision": decision,
            "policy_rules": rules,
            **pricing,
            "explanation": expl,
            "graph": graph,
            "scorecard": {
                "pd": round(sc_pd, 6),
                "score": int(round(float(self.scorecard.score_from_pd(np.array([sc_pd]))[0]))),
                "points": sc_points,
            },
            "features": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fv.items()},
            "feature_labels": {k: FEATURE_LABELS.get(k, k) for k in fv},
            "protected": {"gender": payload.get("gender"), "age_band": age_band(age)},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
