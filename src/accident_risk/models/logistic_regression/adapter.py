"""Logistic regression (scikit-learn): the linear floor of the learned models.

Features are standardised on the training rows. Hour, weekday, month and district enter as one-hot
columns, because a linear model cannot use their numbers directly."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.preprocessing import OneHotEncoder

from ...harness.adapters import ModelAdapter, TrainOnlyPreprocessor, register, undo_class_weight

ONE_HOT = ("district", "hour", "dow", "month")


@register
class LogisticRegression(ModelAdapter):
    name = "logistic_regression"
    description = "scikit-learn logistic regression, scaled + one-hot features, class weights"

    def __init__(self, features=None, C: float = 0.1, max_iter: int = 200, balanced: int = 1, **params):
        super().__init__(features, C=C, max_iter=max_iter, balanced=balanced, **params)

    def _matrix(self, X: pd.DataFrame):
        return sparse.hstack([sparse.csr_matrix(self.pre_.transform(X)), self.enc_.transform(X[self.cat_])],
                             format="csr", dtype="float32")

    def fit(self, X, y, X_val=None, y_val=None):
        self.cat_ = [c for c in ONE_HOT if c == "district" or c in self.features]
        self.num_ = [c for c in self.features if c not in ONE_HOT]
        self.pre_ = TrainOnlyPreprocessor().fit(X, self.num_)
        self.enc_ = OneHotEncoder(handle_unknown="ignore", dtype="float32").fit(X[self.cat_])
        y = np.asarray(y)
        self.w_ = float((y == 0).sum() / max((y == 1).sum(), 1)) if self.params["balanced"] else 1.0
        self.model_ = SkLogisticRegression(C=self.params["C"], max_iter=int(self.params["max_iter"]),
                                           class_weight={0: 1.0, 1: self.w_}).fit(self._matrix(X), y)
        return self

    def predict_proba(self, X):
        return undo_class_weight(self.model_.predict_proba(self._matrix(X))[:, 1], self.w_)

    def tables(self, X):
        names = [*self.num_, *self.enc_.get_feature_names_out(self.cat_)]
        t = pd.DataFrame({"feature": names, "coefficient": self.model_.coef_[0]})
        return {"coefficients": t.sort_values("coefficient", key=abs, ascending=False)}

    def get_params(self):
        n = int(self.model_.n_iter_[0])
        return {**super().get_params(), "iterations": n, "converged": n < int(self.params["max_iter"])}
