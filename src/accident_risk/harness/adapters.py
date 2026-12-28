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
The learned models live in :mod:`accident_risk.models`, one directory each, and are registered the
first time a name is not found here.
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
        from ..models import ADAPTERS, load_adapters
        load_adapters((name,) if name in ADAPTERS else ADAPTERS)     # the API needs XGBoost, but not torch
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name](features=features or [], **params)


class ModelAdapter(ABC):
    name: str = ""
    description: str = ""
    lookback: int = 0          # hours before the first row that the model reads (sequence models)
    needs_graph: bool = False  # the runner calls set_graph with the district adjacency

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

    def set_history(self, X: pd.DataFrame | None) -> None:
        """Feature rows (no labels) of the ``lookback`` hours just before the next frame to predict,
        or before ``X_val`` when called ahead of ``fit``. Only used when ``lookback > 0``."""
        self.history_ = X

    def set_graph(self, districts: list[int], adjacency: np.ndarray) -> None:
        """Symmetric 0/1 matrix of districts that share a border, in ``districts`` order."""
        self.districts_, self.adjacency_ = list(districts), np.asarray(adjacency, dtype="float32")

    def tables(self, X: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Extra tables to log with the run, e.g. feature importance on the rows ``X``."""
        return {}

    def get_params(self) -> dict:
        return {"model": self.name, "n_features": len(self.features), **self.params}

    def save(self, directory) -> dict:
        """Write the fitted weights into ``directory``; return the rest of the fitted state (JSON types only).
        Used by :mod:`accident_risk.harness.store`."""
        raise NotImplementedError(f"{self.name} cannot be stored yet: implement save and restore")

    def restore(self, directory, state: dict) -> "ModelAdapter":
        """The opposite of :meth:`save`; returns self, ready to predict."""
        raise NotImplementedError(f"{self.name} cannot be stored yet: implement save and restore")


class TrainOnlyPreprocessor:
    """Median imputation + standardisation fitted on the training rows only. Works column by column,
    so the full table never exists as a float64 copy."""

    def fit(self, X: pd.DataFrame, columns: list[str]) -> "TrainOnlyPreprocessor":
        self.columns = list(columns)
        stats = []
        for c in self.columns:
            a = X[c].to_numpy(dtype="float64")
            ok = a[~np.isnan(a)]
            med = float(np.median(ok)) if len(ok) else 0.0
            a = np.where(np.isnan(a), med, a)
            stats.append((med, a.mean(), a.std() or 1.0))
        self.median_, self.mean_, self.std_ = np.array(stats, dtype="float64").reshape(-1, 3).T
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.columns)), dtype="float32")
        for j, c in enumerate(self.columns):
            a = X[c].to_numpy(dtype="float64")
            out[:, j] = (np.where(np.isnan(a), self.median_[j], a) - self.mean_[j]) / self.std_[j]
        return out


def time_holdout(X: pd.DataFrame, y: np.ndarray, share: float = 0.1, gap_hours: int = 24):
    """Split training rows into (fit, holdout) by time, for early stopping when no validation period
    is given (rolling folds). ``gap_hours`` between the two keeps the target windows apart."""
    hours = X["hour_utc"].drop_duplicates()
    cut = hours.iloc[int(len(hours) * (1 - share))]
    a = (X["hour_utc"] < cut - pd.Timedelta(hours=gap_hours)).to_numpy()
    b = (X["hour_utc"] >= cut).to_numpy()
    return X[a].reset_index(drop=True), y[a], X[b].reset_index(drop=True), y[b]


def undo_class_weight(p: np.ndarray, w: float) -> np.ndarray:
    """Probability of a model trained with weight ``w`` on the positives, mapped back to the real class
    balance. Strictly increasing, so ranking metrics do not change; calibration (Brier) does."""
    p = np.asarray(p, dtype="float64")
    return p / (p + w * (1 - p))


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
