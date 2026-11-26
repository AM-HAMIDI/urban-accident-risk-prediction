"""Adapter interface, registry, train-only preprocessing and the reference models."""
import numpy as np
import pandas as pd
import pytest

from accident_risk.harness.adapters import (REGISTRY, ModelAdapter, TrainOnlyPreprocessor, make_adapter,
                                            register)


def _frame(n_days=28, seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2024-01-01", periods=24 * n_days, freq="h", tz="UTC")
    X = pd.DataFrame({"district": np.tile([1, 2], len(hours)), "hour_utc": np.repeat(hours, 2)})
    X["hour"] = X["hour_utc"].dt.hour.astype("int8")
    X["dow"] = X["hour_utc"].dt.day_of_week.astype("int8")
    # district 2 is riskier, and 17:00 is the riskiest hour
    p = 0.1 + 0.2 * (X["district"] == 2) + 0.5 * (X["hour"] == 17)
    y = (rng.random(len(X)) < p).astype(int)
    return X, y, p.to_numpy()


def test_registry_contains_reference_models():
    assert {"prior", "district_rate", "historical_rate"} <= set(REGISTRY)
    with pytest.raises(KeyError):
        make_adapter("no_such_model")


def test_register_rejects_duplicates():
    class Dup(ModelAdapter):
        name = "prior"

        def fit(self, X, y, X_val=None, y_val=None):
            return self

        def predict_proba(self, X):
            return np.zeros(len(X))

    with pytest.raises(ValueError):
        register(Dup)


@pytest.mark.parametrize("name", ["prior", "district_rate", "historical_rate"])
def test_reference_models_contract(name):
    X, y, _ = _frame()
    m = make_adapter(name).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X),) and np.all((p >= 0) & (p <= 1)) and np.isfinite(p).all()
    assert m.get_params()["model"] == name


def test_historical_rate_learns_structure_and_shrinks():
    X, y, truth = _frame(n_days=200)
    p = make_adapter("historical_rate", prior_strength=5).fit(X, y).predict_proba(X)
    assert np.corrcoef(p, truth)[0, 1] > 0.9
    # unseen (district, weekday, hour) -> district rate
    unseen = X.head(1).assign(hour=np.int8(30))
    m = make_adapter("historical_rate").fit(X, y)
    assert m.predict_proba(unseen)[0] == pytest.approx(m.district_.loc[1])


def test_preprocessor_uses_training_statistics_only():
    train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0]})
    test = pd.DataFrame({"a": [100.0, np.nan]})
    pp = TrainOnlyPreprocessor().fit(train, ["a"])
    assert pp.median_[0] == 2.0
    out = pp.transform(test)
    filled_train = np.array([1, 2, 2, 3.0])
    assert out[1, 0] == pytest.approx((2 - filled_train.mean()) / filled_train.std(), rel=1e-6)
    assert out[0, 0] == pytest.approx((100 - filled_train.mean()) / filled_train.std(), rel=1e-6)
