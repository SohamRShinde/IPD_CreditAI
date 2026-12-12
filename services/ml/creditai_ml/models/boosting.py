"""XGBoost + LightGBM ensemble with Optuna tuning (paper, Section III-E).

The ensemble averages the two models' *log-odds* margins rather than their
probabilities. That keeps the ensemble additive in log-odds space, so the exact
TreeSHAP contributions returned by each library can simply be averaged and still
sum to the ensemble's output (paper, Eq. 9).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------------------------------- XGBoost
def _xgb_params(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "eta": trial.suggest_float("eta", 0.02, 0.2, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "lambda": trial.suggest_float("lambda", 1e-3, 10.0, log=True),
        "alpha": trial.suggest_float("alpha", 1e-3, 5.0, log=True),
    }


def train_xgb(params: dict, Xtr, ytr, Xva, yva, max_rounds: int, early_stop: int) -> xgb.Booster:
    full = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "nthread": -1,
            "verbosity": 0, "seed": 7, **params}
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dva = xgb.DMatrix(Xva, label=yva)
    return xgb.train(full, dtr, num_boost_round=max_rounds, evals=[(dva, "valid")],
                     early_stopping_rounds=early_stop, verbose_eval=False)


# --------------------------------------------------------------------------- LightGBM
def _lgb_params(trial: optuna.Trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
    }


def train_lgb(params: dict, Xtr, ytr, Xva, yva, max_rounds: int, early_stop: int) -> lgb.Booster:
    full = {"objective": "binary", "metric": "auc", "verbosity": -1, "bagging_freq": 1, "seed": 7,
            "num_threads": 0, **params}
    dtr = lgb.Dataset(Xtr, label=ytr)
    dva = lgb.Dataset(Xva, label=yva, reference=dtr)
    return lgb.train(full, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(early_stop, verbose=False)])


# --------------------------------------------------------------------------- tuning
def tune(kind: str, Xtr, ytr, Xva, yva, n_trials: int, max_rounds: int, early_stop: int,
         on_trial=None) -> tuple[dict, list[dict]]:
    history: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        if kind == "xgb":
            p = _xgb_params(trial)
            bst = train_xgb(p, Xtr, ytr, Xva, yva, max_rounds, early_stop)
            pred = bst.predict(xgb.DMatrix(Xva), iteration_range=(0, bst.best_iteration + 1))
            rounds = bst.best_iteration + 1
        else:
            p = _lgb_params(trial)
            bst = train_lgb(p, Xtr, ytr, Xva, yva, max_rounds, early_stop)
            pred = bst.predict(Xva, num_iteration=bst.best_iteration)
            rounds = bst.best_iteration
        auc = float(roc_auc_score(yva, pred))
        rec = {"trial": trial.number, "auc": round(auc, 5), "rounds": int(rounds),
               "seconds": round(time.perf_counter() - t0, 2), "params": {k: _r(v) for k, v in p.items()}}
        history.append(rec)
        if on_trial:
            on_trial(kind, rec)
        return auc

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=11))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, history


def _r(v):
    return round(v, 5) if isinstance(v, float) else v


# --------------------------------------------------------------------------- ensemble
@dataclass
class BoostedEnsemble:
    columns: list[str]
    xgb_model: xgb.Booster | None = None
    lgb_model: lgb.Booster | None = None
    xgb_params: dict = field(default_factory=dict)
    lgb_params: dict = field(default_factory=dict)

    def fit(self, Xtr: pd.DataFrame, ytr, Xva: pd.DataFrame, yva, max_rounds: int, early_stop: int):
        self.xgb_model = train_xgb(self.xgb_params, Xtr[self.columns], ytr, Xva[self.columns], yva,
                                   max_rounds, early_stop)
        self.lgb_model = train_lgb(self.lgb_params, Xtr[self.columns], ytr, Xva[self.columns], yva,
                                   max_rounds, early_stop)
        return self

    def _xgb_range(self):
        return (0, self.xgb_model.best_iteration + 1)

    def margins(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xc = X[self.columns]
        mx = self.xgb_model.predict(xgb.DMatrix(Xc), output_margin=True, iteration_range=self._xgb_range())
        ml = self.lgb_model.predict(Xc, raw_score=True, num_iteration=self.lgb_model.best_iteration)
        return mx, ml

    def margin(self, X: pd.DataFrame) -> np.ndarray:
        mx, ml = self.margins(X)
        return 0.5 * (mx + ml)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.margin(X)))

    def component_proba(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        mx, ml = self.margins(X)
        return {"xgb": 1 / (1 + np.exp(-mx)), "lgb": 1 / (1 + np.exp(-ml))}

    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Exact TreeSHAP for both models, averaged. Returns (phi[n, p], base[n])."""
        Xc = X[self.columns]
        cx = self.xgb_model.predict(xgb.DMatrix(Xc), pred_contribs=True, iteration_range=self._xgb_range())
        cl = self.lgb_model.predict(Xc, pred_contrib=True, num_iteration=self.lgb_model.best_iteration)
        c = 0.5 * (np.asarray(cx) + np.asarray(cl))
        return c[:, :-1], c[:, -1]

    # ---------------------------------------------------------------- persistence
    def save(self, d: Path, prefix: str) -> None:
        self.xgb_model.save_model(str(d / f"{prefix}_xgb.json"))
        self.lgb_model.save_model(str(d / f"{prefix}_lgb.txt"), num_iteration=self.lgb_model.best_iteration)
        meta = {"columns": self.columns, "xgb_params": self.xgb_params, "lgb_params": self.lgb_params,
                "xgb_best_iteration": int(self.xgb_model.best_iteration),
                "lgb_best_iteration": int(self.lgb_model.best_iteration)}
        (d / f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, d: Path, prefix: str) -> BoostedEnsemble:
        meta = json.loads((d / f"{prefix}_meta.json").read_text())
        ens = cls(columns=meta["columns"], xgb_params=meta["xgb_params"], lgb_params=meta["lgb_params"])
        ens.xgb_model = xgb.Booster()
        ens.xgb_model.load_model(str(d / f"{prefix}_xgb.json"))
        ens.xgb_model.set_attr(best_iteration=str(meta["xgb_best_iteration"]))
        ens.lgb_model = lgb.Booster(model_file=str(d / f"{prefix}_lgb.txt"))
        return ens
