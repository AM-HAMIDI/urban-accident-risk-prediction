"""The adapter interface every model implements, the model registry and the reference models.

A model enters the harness only through an adapter:

    class MyModel(ModelAdapter):
        name = "my_model"
        def fit(self, X, y, X_val=None, y_val=None): ...   # returns self
        def predict_proba(self, X): ...                    # P(y = 1) per row, shape (n,)

``X`` is a DataFrame with the meta columns (``district``, ``hour_utc``), the calendar columns
and the feature columns listed in ``self.features``. Rows are ordered by (hour, district), so
sequence and graph adapters can reshape one period into ``[T, 22, F]``. ``y`` is a 0/1 array.
Anything fitted on data (scalers, imputers, encoders, thresholds) must be fitted inside ``fit``
on the training rows only. :class:`TrainOnlyPreprocessor` does this for tabular models.

Reference models (no learning beyond counting) give the floor that every real model must beat:
``prior`` (base rate), ``district_rate`` and ``historical_rate`` (district x weekday x hour).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

REGISTRY: dict[str, type["ModelAdapter"]] = {}


def register(cls: type["ModelAdapter"]) -> type["ModelAdapter"]:
    if not cls.name or cls.name in REGISTRY:
        raise ValueError(f"adapter name missing or already registered: {cls.name!r}")
    REGISTRY[cls.name] = cls
    return cls


def make_adapter(name: str, features: list[str] | None = None, **params) -> "ModelAdapter":
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name](features=features or [], **params)


class ModelAdapter(ABC):
    name: str = ""
    description: str = ""

    def __init__(self, features: list[str] | None = None, **params):
        self.features = list(features or [])
        self.params = params

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame | None = None,
            y_val: np.ndarray | None = None) -> "ModelAdapter":
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        ...

    def get_params(self) -> dict:
        return {"model": self.name, "n_features": len(self.features), **self.params}


class TrainOnlyPreprocessor:
    """Median imputation + standardisation fitted on the training rows only."""

    def fit(self, X: pd.DataFrame, columns: list[str]) -> "TrainOnlyPreprocessor":
        a = X[columns].to_numpy(dtype="float64")
        self.columns = list(columns)
        self.median_ = np.nan_to_num(np.nanmedian(a, axis=0))
        filled = np.where(np.isnan(a), self.median_, a)
        self.mean_ = filled.mean(axis=0)
        std = filled.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        a = X[self.columns].to_numpy(dtype="float64")
        a = np.where(np.isnan(a), self.median_, a)
        return ((a - self.mean_) / self.std_).astype("float32")


# --------------------------------------------------------------------------- reference models


@register
class PriorRate(ModelAdapter):
    name = "prior"
    description = "constant training base rate (no information)"

    def fit(self, X, y, X_val=None, y_val=None):
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate_)


@register
class DistrictRate(ModelAdapter):
    name = "district_rate"
    description = "training base rate per district"

    def fit(self, X, y, X_val=None, y_val=None):
        s = pd.Series(np.asarray(y, dtype=float), index=X["district"].to_numpy())
        self.global_ = float(s.mean())
        self.rate_ = s.groupby(level=0).mean()
        return self

    def predict_proba(self, X):
        return X["district"].map(self.rate_).fillna(self.global_).to_numpy(dtype=float)


@register
class HistoricalRate(ModelAdapter):
    """Rate per (district, weekday, local hour) over the training period, shrunk towards the
    district rate: (positives + m * district_rate) / (n + m), m = ``prior_strength``."""

    name = "historical_rate"
    description = "training rate per district x weekday x hour, shrunk to the district rate"

    def __init__(self, features=None, prior_strength: float = 20.0, **params):
        super().__init__(features, prior_strength=prior_strength, **params)
        self.m = float(prior_strength)

    @staticmethod
    def _key(X):
        return X["district"].astype("int64").to_numpy() * 1000 + X["dow"].astype("int64").to_numpy() * 100 \
            + X["hour"].astype("int64").to_numpy()

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y, dtype=float)
        self.global_ = float(y.mean())
        self.district_ = pd.Series(y).groupby(X["district"].to_numpy()).mean()
        g = pd.DataFrame({"k": self._key(X), "d": X["district"].to_numpy(), "y": y}).groupby("k")
        stats = g.agg(pos=("y", "sum"), n=("y", "size"), d=("d", "first"))
        prior = stats["d"].map(self.district_)
        self.rate_ = (stats["pos"] + self.m * prior) / (stats["n"] + self.m)
        return self

    def predict_proba(self, X):
        p = pd.Series(self._key(X)).map(self.rate_)
        fallback = X["district"].map(self.district_).fillna(self.global_).to_numpy(dtype=float)
        return np.where(p.isna(), fallback, p.to_numpy(dtype=float))
