"""XGBoost (Chen & Guestrin, 2016): the baseline that the deep models have to beat.

Missing values are passed on as they are. ``scale_pos_weight`` is the class ratio of the training rows,
and its effect on the probabilities is undone afterwards. The number of trees comes from early stopping
on PR-AUC. :meth:`explain` gives exact TreeSHAP values, computed by XGBoost itself."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from ...harness.adapters import ModelAdapter, register, time_holdout, undo_class_weight

DEFAULTS = {"max_depth": 6, "learning_rate": 0.08, "min_child_weight": 20.0, "subsample": 0.8,
            "colsample_bytree": 0.6, "reg_lambda": 5.0, "gamma": 0.0, "max_bin": 256, "seed": 0}
WEIGHTS = "model.ubj"                                   # XGBoost's own binary format


@register
class XGBoost(ModelAdapter):
    name = "xgboost"
    description = "XGBoost histogram trees, early stopping on PR-AUC, TreeSHAP"

    def __init__(self, features=None, rounds: int = 1500, patience: int = 50, balanced: int = 1, **params):
        super().__init__(features, rounds=rounds, patience=patience, balanced=balanced, **{**DEFAULTS, **params})

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y)
        if X_val is None:
            X, y, X_val, y_val = time_holdout(X, y)
        p = self.params
        self.w_ = float((y == 0).sum() / max((y == 1).sum(), 1)) if p["balanced"] else 1.0
        dtr = xgb.QuantileDMatrix(X[self.features], y, max_bin=int(p["max_bin"]))
        dva = xgb.QuantileDMatrix(X_val[self.features], y_val, ref=dtr)
        self.booster_ = xgb.train({**{k: p[k] for k in p if k not in ("rounds", "patience", "balanced")},
                                   "objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist",
                                   "scale_pos_weight": self.w_},
                                  dtr, num_boost_round=int(p["rounds"]), evals=[(dva, "stop")],
                                  early_stopping_rounds=int(p["patience"]), verbose_eval=False)
        self.trees_ = self.booster_.best_iteration + 1
        self.booster_ = self.booster_[: self.trees_]
        return self

    def predict_proba(self, X):
        return undo_class_weight(self.booster_.inplace_predict(X[self.features]), self.w_)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP value of every feature per row, in log-odds of the class-weighted model. A row sums, with
        the ``bias`` column, to the raw model output."""
        c = self.booster_.predict(xgb.DMatrix(X[self.features]), pred_contribs=True)
        return pd.DataFrame(c, columns=[*self.features, "bias"], index=X.index)

    def tables(self, X):
        s = self.explain(X.sample(min(len(X), 5000), random_state=0)).drop(columns="bias")
        t = pd.DataFrame({"feature": s.columns, "mean_abs_shap": s.abs().mean().to_numpy()})
        return {"shap_importance": t.sort_values("mean_abs_shap", ascending=False)}

    def save(self, directory):
        self.booster_.save_model(directory / WEIGHTS)
        return {"w": self.w_, "trees": self.trees_}

    def restore(self, directory, state):
        self.booster_ = xgb.Booster(model_file=directory / WEIGHTS)
        self.w_, self.trees_ = float(state["w"]), int(state["trees"])
        return self

    def get_params(self):
        return {**super().get_params(), "trees": self.trees_, "scale_pos_weight": self.w_}
