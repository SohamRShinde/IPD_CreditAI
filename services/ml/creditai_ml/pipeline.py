"""Eight-stage training pipeline (paper, Fig. 1).

Every stage writes progress to ``stages.json`` and every artefact needed to
reproduce or audit a prediction to the run directory.
"""

from __future__ import annotations

import json
import platform
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import __version__, registry
from .config import DEFAULT_CONFIG, RUNS_DIR, ensure_dirs, load_config
from .data.loader import load_or_generate, stratified_splits
from .evaluation import metrics as M
from .explain.reasons import GROUP_META, column_groups, global_importance
from .fairness.audit import run_audit
from .features.engineering import TabularPreprocessor, build_features, protected_attributes
from .features.woe import WoEBinner
from .graph.build import build_graph
from .graph.fallback import PCAEmbedder, torch_available
from .graph.sage import SAGEInference, node_inputs, train_graphsage
from .models.boosting import BoostedEnsemble, tune
from .models.calibration import IsotonicCalibrator
from .models.scorecard import Scorecard
from .risk import engine as risk
from .schema import CATEGORICAL_FEATURES, EMBEDDING_PREFIX, NUMERIC_FEATURES, TARGET
from .tracking import RunTracker


def new_run_id() -> str:
    return datetime.now(UTC).strftime("run-%Y%m%d-%H%M%S")


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def run_pipeline(config_path: str | Path | None = None, run_id: str | None = None, graph_method: str | None = None,
                 n_trials: int | None = None, echo: bool = True) -> str:
    ensure_dirs()
    cfg = load_config(config_path)
    if graph_method:
        cfg["graph"]["method"] = graph_method
    if n_trials is not None:
        cfg["boosting"]["n_trials"] = n_trials
    run_id = run_id or new_run_id()
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path or DEFAULT_CONFIG, run_dir / "config.toml")
    _dump(run_dir / "config.json", cfg)

    T = RunTracker(run_dir, run_id, meta={"graph_method": cfg["graph"]["method"],
                                          "n_trials": cfg["boosting"]["n_trials"]}, echo=echo)
    log = T.log
    t_start = time.perf_counter()

    # ================================================================ 1. data
    with T.stage("data"):
        df, source = load_or_generate(cfg)
        log(f"{source}: {len(df):,} applicants, {df.shape[1]} columns")
        y = df[TARGET].to_numpy()
        sp = stratified_splits(df, cfg)
        tr, va, ca, te = sp.train, sp.valid, sp.calib, sp.test
        for name, ix in sp.as_dict().items():
            log(f"split {name:<5} {len(ix):>6,} rows  default rate {y[ix].mean():.4f}")
        ring = df["_GT_RING_ID"].to_numpy() if "_GT_RING_ID" in df else None
        household = df["_GT_HOUSEHOLD_ID"].to_numpy() if "_GT_HOUSEHOLD_ID" in df else None
        data_summary = {
            "source": source, "rows": int(len(df)), "default_rate": round(float(y.mean()), 4),
            "splits": {k: {"rows": int(len(v)), "default_rate": round(float(y[v].mean()), 4)} for k, v in sp.as_dict().items()},
        }

    # ================================================================ 2. features + WoE
    with T.stage("features"):
        feats = build_features(df)
        prot = protected_attributes(df)
        pre = TabularPreprocessor().fit(feats.iloc[tr])
        log(f"engineered {len(NUMERIC_FEATURES)} numeric + {len(CATEGORICAL_FEATURES)} categorical features")
        binner = WoEBinner(cfg["woe"]["initial_bins"], cfg["woe"]["min_bin_share"])
        binner.fit(feats.iloc[tr][NUMERIC_FEATURES + CATEGORICAL_FEATURES], y[tr], CATEGORICAL_FEATURES)
        selected = binner.select(cfg["woe"]["min_iv"])
        iv = binner.iv_table()
        for r in iv[:6]:
            log(f"IV {r['feature']:<22} {r['iv']:.4f}  ({r['bins']} bins)")
        log(f"selected {len(selected)} of {len(iv)} variables with IV >= {cfg['woe']['min_iv']}")
        woe_all = binner.transform(feats, selected)

    # ================================================================ 3. graph
    with T.stage("graph"):
        graph = build_graph(df, cfg["graph"]["max_group_size"])
        gstats = graph.stats(ring)
        log(f"graph: {gstats['nodes']:,} nodes, {gstats['edges']:,} edges {gstats['edges_by_type']}")
        log(f"{gstats['connected_share']:.1%} of applicants have at least one link; "
            f"{gstats['components']:,} connected groups")
        dense = pre.transform_dense(feats)
        method = cfg["graph"]["method"]
        sage_history, sage_meta = [], {}
        if method == "graphsage" and not torch_available():
            log("torch not installed -> falling back to PCA embeddings")
            method = "pca"
        if method == "graphsage":
            x_self, x_msg = node_inputs(dense, graph.degree_by_type())
            log(f"GraphSAGE: 2 layers, mean aggregator; self {x_self.shape[1]} / message {x_msg.shape[1] + 2} -> "
                f"{cfg['graph']['hidden_dim']} -> {cfg['graph']['embedding_dim']} (relational signal only)")
            res = train_graphsage(x_self, x_msg, graph, y, tr, va, cfg, log=log)
            emb = res.embeddings
            sage_history = res.history
            sage_meta = {"best_epoch": res.best_epoch, "best_val_auc": round(res.best_val_auc, 4),
                         "self_dim": int(x_self.shape[1]),
                         "message_dim": int(x_msg.shape[1] + 2)}
            SAGEInference(res.weights, res.store_messages, res.store_h1).save(run_dir / "sage.npz")
            log(f"embeddings written (out-of-fold for training rows, {cfg['graph']['oof_folds']} folds)")
        else:
            pca = PCAEmbedder(cfg["graph"]["embedding_dim"]).fit(dense[tr])
            emb = pca.transform(dense)
            joblib.dump(pca, run_dir / "pca.joblib")
            sage_meta = {"explained_variance": round(pca.explained_variance, 4)}
            log(f"PCA fallback: {cfg['graph']['embedding_dim']} components, "
                f"{pca.explained_variance:.1%} variance explained (no relational signal)")
        emb_cols = [f"{EMBEDDING_PREFIX}{i}" for i in range(emb.shape[1])]
        emb_df = pd.DataFrame(emb, columns=emb_cols, index=df.index)
        known = np.full(len(df), -1, dtype=np.int8)
        known[tr] = y[tr]
        joblib.dump(graph, run_dir / "graph.joblib", compress=3)
        np.save(run_dir / "known_outcomes.npy", known)

    # ================================================================ 4. training
    with T.stage("training"):
        b = cfg["boosting"]
        Xtab = pre.transform_gbm(feats)
        Xall = pd.concat([Xtab, emb_df], axis=1)
        tab_cols, all_cols = list(Xtab.columns), list(Xall.columns)

        sc = Scorecard(selected, cfg["scorecard"]["pdo"], cfg["scorecard"]["base_score"],
                       cfg["scorecard"]["base_odds"], cfg["scorecard"]["C"]).fit(woe_all.iloc[tr], y[tr], binner)
        log(f"scorecard fitted on {len(selected)} WoE variables; valid AUC "
            f"{M.summary(y[va], sc.predict_proba(woe_all.iloc[va]))['auc']:.4f}")

        best_trial = {"xgb": 0.0, "lgb": 0.0}

        def on_trial(kind, rec):
            if rec["auc"] > best_trial[kind]:
                best_trial[kind] = rec["auc"]
            if rec["trial"] % 5 == 4 or rec["trial"] == 0:
                log(f"optuna {kind} trial {rec['trial'] + 1:>2}/{b['n_trials']}  AUC {rec['auc']:.4f}  "
                    f"best {best_trial[kind]:.4f}")

        tuning = {}
        params = {}
        for kind in ("xgb", "lgb"):
            p, hist = tune(kind, Xall.iloc[tr][tab_cols], y[tr], Xall.iloc[va][tab_cols], y[va], b["n_trials"],
                           b["max_rounds"], b["early_stopping_rounds"], on_trial=on_trial)
            params[kind], tuning[kind] = p, {"best_params": p, "trials": hist}
            log(f"{kind} best params {p}")

        ens_tab = BoostedEnsemble(tab_cols, xgb_params=params["xgb"], lgb_params=params["lgb"]).fit(
            Xall.iloc[tr], y[tr], Xall.iloc[va], y[va], b["max_rounds"], b["early_stopping_rounds"])
        ens = BoostedEnsemble(all_cols, xgb_params=params["xgb"], lgb_params=params["lgb"]).fit(
            Xall.iloc[tr], y[tr], Xall.iloc[va], y[va], b["max_rounds"], b["early_stopping_rounds"])
        log(f"ensemble (tabular only)      valid AUC {M.summary(y[va], ens_tab.predict_proba(Xall.iloc[va]))['auc']:.4f}")
        log(f"ensemble (+ graph embedding) valid AUC {M.summary(y[va], ens.predict_proba(Xall.iloc[va]))['auc']:.4f}")
        log("same hyper-parameters for both, so the difference isolates the graph features")

    # ================================================================ 5. calibration + evaluation
    with T.stage("calibration"):
        cal = IsotonicCalibrator().fit(ens.predict_proba(Xall.iloc[ca]), y[ca])
        cal_tab = IsotonicCalibrator().fit(ens_tab.predict_proba(Xall.iloc[ca]), y[ca])
        log(f"isotonic regression fitted on {len(ca):,} held-out calibration rows "
            f"({len(cal.model.X_thresholds_)} steps)")
        yt = y[te]
        Xt = Xall.iloc[te]
        p = {
            "scorecard": sc.predict_proba(woe_all.iloc[te]),
            "xgb": ens.component_proba(Xt)["xgb"],
            "lgb": ens.component_proba(Xt)["lgb"],
            "ensemble_tabular": ens_tab.predict_proba(Xt),
            "ensemble_graph_raw": ens.predict_proba(Xt),
        }
        p["ensemble_tabular_calibrated"] = cal_tab.transform(p["ensemble_tabular"])
        p["final"] = cal.transform(p["ensemble_graph_raw"])
        labels = {
            "scorecard": "WoE + logistic regression scorecard",
            "xgb": "XGBoost (+ graph)",
            "lgb": "LightGBM (+ graph)",
            "ensemble_tabular": "XGBoost + LightGBM ensemble (tabular only)",
            "ensemble_tabular_calibrated": "Tabular ensemble + isotonic",
            "ensemble_graph_raw": "Ensemble + graph embeddings (raw)",
            "final": "Ensemble + graph + isotonic (final)",
        }
        models = {}
        for k, v in p.items():
            s = M.summary(yt, v)
            s.update(M.bootstrap_auc(yt, v, cfg["evaluation"]["bootstrap_samples"]))
            s["label"] = labels[k]
            models[k] = s
            log(f"test {labels[k]:<44} AUC {s['auc']:.4f} [{s['auc_ci_low']:.4f}, {s['auc_ci_high']:.4f}]  "
                f"KS {s['ks']:.4f}  Brier {s['brier']:.4f}")
        graph_lift = M.paired_bootstrap_delta(yt, p["ensemble_tabular"], p["ensemble_graph_raw"],
                                              cfg["evaluation"]["bootstrap_samples"])
        sc_vs_final = M.paired_bootstrap_delta(yt, p["scorecard"], p["final"], cfg["evaluation"]["bootstrap_samples"])
        log(f"graph lift dAUC {graph_lift['delta_auc']:+.4f} 95% CI [{graph_lift['ci_low']:+.4f}, {graph_lift['ci_high']:+.4f}]")

        # segment analysis
        segs = {"all": np.ones(len(te), bool)}
        ext_missing = feats["EXT_MISSING"].to_numpy()[te]
        segs["thin_file"] = ext_missing >= 2
        deg = np.bincount(graph.src, minlength=graph.n)[te]
        segs["linked"] = deg > 0
        segs["isolated"] = deg == 0
        if ring is not None:
            segs["planted_ring_members"] = ring[te] >= 0
        if household is not None:
            segs["households"] = household[te] >= 0
        dec_tab = risk.vector_decisions(p["ensemble_tabular_calibrated"], cfg["policy"])
        dec_fin = risk.vector_decisions(p["final"], cfg["policy"])
        segments = []
        for name, m in segs.items():
            ym = yt[m]
            row = {"segment": name, "n": int(m.sum()), "observed_default_rate": round(float(ym.mean()), 4),
                   "mean_pd_tabular": round(float(p["ensemble_tabular_calibrated"][m].mean()), 4),
                   "mean_pd_final": round(float(p["final"][m].mean()), 4)}
            if ym.min() != ym.max() and m.sum() >= 50:
                row["auc_tabular"] = round(float(M.summary(ym, p["ensemble_tabular"][m])["auc"]), 4)
                row["auc_final"] = round(float(M.summary(ym, p["final"][m])["auc"]), 4)
            bads = ym == 1
            if bads.any():
                row["bads_approved_tabular"] = round(float((dec_tab[m][bads] == "APPROVE").mean()), 4)
                row["bads_approved_final"] = round(float((dec_fin[m][bads] == "APPROVE").mean()), 4)
            segments.append(row)

        tr_scores = cal.transform(ens.predict_proba(Xall.iloc[tr]))
        psi_val = M.psi(tr_scores, p["final"])
        log(f"PSI train -> test {psi_val:.4f}")
        pts = lambda arr: np.array([risk.score_points(v) for v in arr])  # noqa: E731
        score_edges = np.unique(np.quantile(pts(tr_scores), np.linspace(0, 1, 11)))
        reference = {
            "score_edges": score_edges.tolist(),
            "train_share": M.histogram(pts(tr_scores), score_edges),
            "test_share": M.histogram(pts(p["final"]), score_edges),
            "train_mean_pd": round(float(tr_scores.mean()), 4),
            "approval_rate_test": round(float((dec_fin == "APPROVE").mean()), 4),
        }
        hist_edges = np.linspace(300, 900, 31)
        curves = {
            "roc": {k: M.roc_points(yt, p[k]) for k in ("scorecard", "ensemble_tabular", "final")},
            "reliability": {"raw": M.reliability(yt, p["ensemble_graph_raw"]), "calibrated": M.reliability(yt, p["final"])},
            "ks": M.ks_curve(yt, p["final"]),
            "calibration_mapping": cal.mapping(),
            "score_distribution": {
                "edges": hist_edges.tolist(),
                "good": M.histogram(pts(p["final"][yt == 0]), hist_edges),
                "bad": M.histogram(pts(p["final"][yt == 1]), hist_edges),
            },
        }
        metrics = {
            "models": models, "graph_lift": graph_lift, "scorecard_vs_final": sc_vs_final, "segments": segments,
            "psi_train_test": round(psi_val, 5), "test_rows": int(len(te)),
        }

    # ================================================================ 6. risk engine
    with T.stage("risk"):
        credit = df["AMT_CREDIT"].to_numpy()[te]
        ai = feats["ANNUITY_INCOME_RATIO"].to_numpy()[te]
        age = feats["AGE_YEARS"].to_numpy()[te]
        pdf = p["final"]
        rates = np.array([risk.risk_based_rate(v, cfg["risk"]) for v in pdf])
        el = pdf * cfg["risk"]["lgd"] * credit * cfg["risk"]["ccf"]
        decisions = np.array([risk.decide(v, a, r, cfg["policy"])[0] for v, a, r in zip(pdf, age, ai, strict=True)])
        grades = np.array([risk.grade(v) for v in pdf])
        grade_table = []
        for g in ["A", "B", "C", "D", "E", "F"]:
            m = grades == g
            if m.any():
                grade_table.append({"grade": g, "n": int(m.sum()), "share": round(float(m.mean()), 4),
                                    "mean_pd": round(float(pdf[m].mean()), 4),
                                    "observed_default_rate": round(float(yt[m].mean()), 4),
                                    "mean_rate": round(float(rates[m].mean()), 4)})
        decision_table = []
        for d in ["APPROVE", "REFER", "DECLINE"]:
            m = decisions == d
            decision_table.append({"decision": d, "n": int(m.sum()), "share": round(float(m.mean()), 4),
                                   "observed_default_rate": round(float(yt[m].mean()), 4) if m.any() else None,
                                   "expected_loss": round(float(el[m].sum()), 0),
                                   "exposure": round(float(credit[m].sum()), 0)})
        risk_report = {"grades": grade_table, "decisions": decision_table,
                       "portfolio_expected_loss": round(float(el.sum()), 0),
                       "portfolio_exposure": round(float(credit.sum()), 0),
                       "policy": cfg["policy"], "pricing": cfg["risk"]}
        for r in decision_table:
            log(f"{r['decision']:<8} {r['share']:.1%} of test applicants, observed default "
                f"{(r['observed_default_rate'] or 0):.3f}")
        log(f"portfolio EL {risk_report['portfolio_expected_loss']:,.0f} on exposure "
            f"{risk_report['portfolio_exposure']:,.0f}")

    # ================================================================ 7. explanation
    with T.stage("explain"):
        rng = np.random.default_rng(3)
        sample = rng.choice(te, size=min(3000, len(te)), replace=False)
        phi, base = ens.shap_values(Xall.iloc[sample])
        err = np.abs(base + phi.sum(1) - ens.margin(Xall.iloc[sample])).max()
        log(f"TreeSHAP on {len(sample):,} rows; additivity check max |base + sum(phi) - f(x)| = {err:.2e}")
        importance = global_importance(phi, all_cols)
        groups = column_groups(all_cols)
        gsum = np.stack([phi[:, groups[k]].sum(1) for k in groups], 1)
        keys = list(groups)
        sample_dec = risk.vector_decisions(cal.transform(1 / (1 + np.exp(-(base + phi.sum(1))))), cfg["policy"])
        declined = sample_dec == "DECLINE"
        top = gsum[declined].argmax(1) if declined.any() else np.array([], int)
        freq = np.bincount(top, minlength=len(keys)) / max(len(top), 1)
        importance["top_reason_among_declines"] = sorted(
            [{"group": k, **GROUP_META[k], "share": round(float(f), 4)} for k, f in zip(keys, freq, strict=True) if f > 0],
            key=lambda r: -r["share"])
        importance["additivity_max_error"] = float(err)
        for r in importance["by_group"][:5]:
            log(f"mean|SHAP| {r['label']:<28} {r['mean_abs_shap']:.4f}")

    # ================================================================ 8. fairness
    with T.stage("fairness"):
        approved = decisions == "APPROVE"
        fairness = run_audit(approved, prot.iloc[te].reset_index(drop=True), yt, cfg)
        for attr, a in fairness["attributes"].items():
            flag = "FLAG" if a["flagged"] else "ok"
            log(f"{attr:<12} DIR {a['disparate_impact_ratio']:.3f}  DPD {a['demographic_parity_difference']:.3f}  {flag}")

    # ================================================================ persist
    pre_path = run_dir / "preprocess.joblib"
    joblib.dump({"pre": pre, "binner": binner, "scorecard": sc, "calibrator": cal, "selected": selected}, pre_path)
    ens.save(run_dir, "final")
    ens_tab.save(run_dir, "tabular")
    joblib.dump(cal_tab, run_dir / "calibrator_tabular.joblib")
    holdout = df.iloc[te].drop(columns=[c for c in df.columns if c.startswith("_GT_")])
    holdout.to_csv(run_dir / "holdout.csv.gz", index=False, compression="gzip")

    _dump(run_dir / "metrics.json", metrics)
    _dump(run_dir / "curves.json", curves)
    _dump(run_dir / "woe.json", {"iv": iv, "selected": selected, "features": binner.report()})
    _dump(run_dir / "scorecard.json", {"intercept": float(sc.model.intercept_[0]), "factor": sc.factor,
                                       "offset": sc.offset, "pdo": sc.pdo, "base_score": sc.base_score,
                                       "base_odds": sc.base_odds, "table": sc.table(binner)})
    _dump(run_dir / "importance.json", importance)
    _dump(run_dir / "fairness.json", fairness)
    _dump(run_dir / "graph.json", {"method": method, "stats": gstats, "training": sage_history, **sage_meta,
                                   "config": cfg["graph"]})
    _dump(run_dir / "tuning.json", tuning)
    _dump(run_dir / "risk.json", risk_report)
    _dump(run_dir / "reference.json", reference)
    _dump(run_dir / "data.json", data_summary)

    final = models["final"]
    manifest = {
        "run_id": run_id,
        "created_at": T.state["started_at"],
        "package_version": __version__,
        "python": platform.python_version(),
        "graph_method": method,
        "n_trials": cfg["boosting"]["n_trials"],
        "features": {"tabular": len(tab_cols), "embedding": len(emb_cols), "scorecard": len(selected)},
        "headline": {k: final[k] for k in ("auc", "gini", "ks", "average_precision", "brier", "ece")},
        "graph_lift": graph_lift,
        "psi": metrics["psi_train_test"],
        "fairness_flagged": fairness["flagged"],
        "duration_s": round(time.perf_counter() - t_start, 1),
    }
    _dump(run_dir / "manifest.json", manifest)
    registry.register({"run_id": run_id, "created_at": manifest["created_at"], "graph_method": method,
                       "auc": final["auc"], "ks": final["ks"], "gini": final["gini"], "brier": final["brier"],
                       "psi": manifest["psi"], "graph_lift": graph_lift["delta_auc"],
                       "fairness_flagged": fairness["flagged"], "duration_s": manifest["duration_s"],
                       "status": "candidate"})
    log(f"run complete in {manifest['duration_s']}s -> {run_dir}")
    T.finish()
    return run_id
