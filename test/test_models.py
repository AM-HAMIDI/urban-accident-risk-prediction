"""The learned models: pinned sources, the contract every adapter must keep, and per-model checks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")
import torch  # noqa: E402

from accident_risk.harness.adapters import REGISTRY, make_adapter, time_holdout, undo_class_weight  # noqa: E402
from accident_risk.models import ADAPTERS, fetch, load_adapters  # noqa: E402

load_adapters()
ROOT = Path(__file__).resolve().parents[1]
SEQUENCE = ["lstm", "tgcn", "stgcn"]
GRAPH = ["tgcn", "stgcn"]
FEATURES = ["hour", "dow", "month", "x", "noise", "gap"]
DISTRICTS = [1, 2, 3, 4]
CHAIN = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype="float32")   # 1-2-3-4
SMALL = {"logistic_regression": {}, "xgboost": {"rounds": 80, "min_child_weight": 5},
         **{m: {"window": 10, "epochs": 6, "batch_size": 32, "lr": 5e-3, "hours_per_epoch": 2000} for m in SEQUENCE}}


def frame(hours=1500, seed=0, start="2024-01-01"):
    """Crash risk depends on the hour of day and on the feature x of the current hour."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    n = len(DISTRICTS)
    X = pd.DataFrame({"district": np.tile(np.array(DISTRICTS, dtype="int16"), hours), "hour_utc": np.repeat(t, n)})
    X["hour"], X["dow"] = X["hour_utc"].dt.hour.astype("int8"), X["hour_utc"].dt.day_of_week.astype("int8")
    X["month"] = X["hour_utc"].dt.month.astype("int8")
    X["x"], X["noise"] = (rng.normal(size=len(X)).astype("float32") for _ in range(2))
    X["gap"] = np.where(rng.random(len(X)) < 0.2, np.nan, 1.0).astype("float32")       # missing values
    logit = -1.8 + 1.5 * X["x"] + 1.5 * X["hour"].between(15, 18)
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-logit))).astype("int8").to_numpy()
    return X, y


def build(name, **params):
    m = make_adapter(name, FEATURES, **{**SMALL[name], **params})
    if m.needs_graph:
        m.set_graph(DISTRICTS, CHAIN)
    return m


@pytest.fixture(scope="module")
def data():
    X, y = frame(2200)
    a, b = 1500 * 4, 1800 * 4
    cut = lambda i, j: (X.iloc[i:j].reset_index(drop=True), y[i:j])   # noqa: E731
    return {"train": cut(0, a), "val": cut(a, b), "test": cut(b, len(X)), "all": (X, y), "test_start": b}


@pytest.fixture(scope="module")
def fitted(data):
    out = {}
    for name in ADAPTERS:
        m = build(name)
        if m.lookback:
            m.set_history(data["train"][0].tail(m.lookback * 4).reset_index(drop=True))
        out[name] = m.fit(*data["train"], *data["val"])
    return out


def predict(m, data, X=None):
    """Test predictions with the preceding hours as history, as the runner does it."""
    if m.lookback:
        i = data["test_start"]
        m.set_history(data["all"][0].iloc[i - m.lookback * 4: i].reset_index(drop=True))
    return m.predict_proba(data["test"][0] if X is None else X)


# --------------------------------------------------------------------------- upstream sources


@pytest.mark.parametrize("model", [d.name for d in fetch.model_dirs()])
def test_upstream_files_are_unmodified(model):
    rows = fetch.check(model, ROOT)
    assert not [r["file"] for r in rows if r["state"] == "modified"]
    assert not [r["file"] for r in rows if r["committed"] and r["state"] == "missing"]
    for src in fetch.load_manifest(model)["sources"]:
        assert len(src["commit"]) == 40 and src["license"]
        assert src["license"] != "none stated" or not src["committed"]    # never redistribute unlicensed code


@pytest.mark.parametrize("model, package", [("logistic_regression", "sklearn"), ("xgboost", "xgboost"),
                                            ("lstm", "torch")])
def test_library_source_is_the_code_that_runs(model, package):
    src = fetch.load_manifest(model)["sources"][0]
    version = __import__(package).__version__.split("+")[0]
    if version != src["ref"].lstrip("v"):
        pytest.skip(f"installed {package} {version}, vendored source {src['ref']}")
    site = Path(__import__(package).__file__).parents[1]
    files = [f for f in src["files"] if f.endswith(".py")]
    assert files
    for f in files:
        assert (site / f.removeprefix("python-package/")).read_bytes() \
            == (fetch.MODELS_DIR / model / "upstream" / f).read_bytes(), f


def test_every_model_directory_follows_the_template():
    assert set(ADAPTERS) <= set(REGISTRY)
    for name in ADAPTERS:
        d = fetch.MODELS_DIR / name
        assert (d / "SOURCE.json").exists() and (d / "adapter.py").exists() and (d / "upstream").is_dir()
    import accident_risk.models._template.adapter as t
    X, y = frame(50)
    assert t.TabularTemplate(FEATURES).fit(X, y).predict_proba(X).shape == (len(X),)
    assert t.TabularTemplate.name not in REGISTRY


def test_upstream_imports_do_not_leak():
    for name in ("utils", "model", "models", "script", "tasks"):
        f = getattr(sys.modules.get(name), "__file__", None) or ""
        assert "upstream" not in f
    assert not [p for p in sys.path if "upstream" in p]


def test_fetch_rejects_changed_content(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_download", lambda url: b"something else")
    with pytest.raises(ValueError, match="pinned hash"):
        fetch.fetch("tgcn", tmp_path, kinds=("data",))
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


# --------------------------------------------------------------------------- contract, all models


@pytest.mark.parametrize("name", ADAPTERS)
def test_learns_and_is_calibrated(name, fitted, data):
    from sklearn.metrics import average_precision_score
    y = data["test"][1]
    p = predict(fitted[name], data)
    assert p.shape == (len(y),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert average_precision_score(y, p) > 1.6 * y.mean()        # a constant model scores y.mean()
    assert p.mean() == pytest.approx(y.mean(), abs=0.06)         # class weights are undone


@pytest.mark.parametrize("name", ADAPTERS)
def test_later_rows_do_not_change_earlier_predictions(name, fitted, data):
    X = data["test"][0]
    k = 200 * 4
    changed = X.copy()
    changed.loc[k:, ["x", "noise"]] = 50.0
    a, b = predict(fitted[name], data), predict(fitted[name], data, changed)
    np.testing.assert_allclose(a[:k], b[:k], atol=1e-6)
    assert np.abs(a[k:] - b[k:]).max() > 0.01


@pytest.mark.parametrize("name", ADAPTERS)
def test_test_rows_do_not_influence_each_other_through_scaling(name, fitted, data):
    """Predicting a slice gives the same values as predicting the whole period (nothing is refitted)."""
    X = data["test"][0]
    whole = predict(fitted[name], data)
    part = predict(fitted[name], data, X.iloc[: 100 * 4])
    np.testing.assert_allclose(part, whole[: 100 * 4], atol=1e-5)


@pytest.mark.parametrize("name", ADAPTERS)
def test_same_seed_same_model_and_fit_without_validation(name, data):
    X, y = (v[: 700 * 4] for v in data["train"])
    small = {"epochs": 1} if name in SEQUENCE else {}
    a, b = (build(name, **small).fit(X, y).predict_proba(X) for _ in range(2))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_time_holdout_is_later_and_separated():
    X, y = frame(500)
    Xa, ya, Xb, yb = time_holdout(X, y, 0.2, gap_hours=24)
    assert Xb["hour_utc"].min() - Xa["hour_utc"].max() > pd.Timedelta(hours=24)
    assert len(Xa) == len(ya) and len(Xb) == len(yb) == 100 * 4


def test_undo_class_weight_restores_odds():
    p, w = np.array([0.1, 0.5, 0.9]), 7.0
    weighted = p * w / (p * w + 1 - p)
    np.testing.assert_allclose(undo_class_weight(weighted, w), p)


# --------------------------------------------------------------------------- tabular models


def test_logistic_regression_coefficients(fitted):
    t = fitted["logistic_regression"].tables(None)["coefficients"].set_index("feature")["coefficient"]
    assert t["x"] > 1 and abs(t["noise"]) < 0.3
    assert t["hour_16"] > t["hour_3"]


def test_logistic_regression_reports_convergence(fitted, data):
    assert fitted["logistic_regression"].get_params()["converged"]
    with pytest.warns(Warning, match="converge"):
        short = build("logistic_regression", max_iter=1).fit(*data["train"])
    assert not short.get_params()["converged"]


def test_xgboost_shap_sums_to_the_model_output(fitted, data):
    import xgboost as xgb
    m, X = fitted["xgboost"], data["test"][0].head(200)
    s = m.explain(X)
    raw = m.booster_.predict(xgb.DMatrix(X[FEATURES]), output_margin=True)
    np.testing.assert_allclose(s.sum(axis=1), raw, atol=1e-3)
    assert m.tables(X)["shap_importance"].iloc[0]["feature"] == "x"


def test_xgboost_keeps_only_the_best_trees(fitted):
    m = fitted["xgboost"]
    assert m.booster_.num_boosted_rounds() == m.trees_ <= m.params["rounds"]


# --------------------------------------------------------------------------- sequence and graph models


@pytest.mark.parametrize("name", SEQUENCE)
def test_history_makes_period_boundaries_seamless(name, fitted, data):
    m = fitted[name]
    X, _ = data["all"]
    m.set_history(None)
    full = m.predict_proba(X)
    np.testing.assert_allclose(predict(m, data), full[data["test_start"]:], atol=1e-5)


@pytest.mark.parametrize("name", SEQUENCE)
def test_rejects_incomplete_grid_and_gaps(name, fitted, data):
    m, X = fitted[name], data["test"][0]
    m.set_history(None)
    with pytest.raises(ValueError, match="grid"):
        m.predict_proba(X.iloc[1:41])
    with pytest.raises(ValueError, match="consecutive"):
        m.predict_proba(pd.concat([X.iloc[:40], X.iloc[80:120]]))
    m.set_history(data["train"][0].tail(40))
    with pytest.raises(ValueError, match="history"):
        m.predict_proba(X)


@pytest.mark.parametrize("name, reaches", [("lstm", False), ("tgcn", True), ("stgcn", True)])
def test_only_graph_models_see_neighbours(name, reaches, fitted, data):
    """Change district 2 only: its neighbour 1 reacts in graph models and never in the LSTM."""
    X = data["test"][0].head(100 * 4)
    changed = X.copy()
    changed.loc[changed["district"] == 2, "x"] += 5
    a, b = (predict(fitted[name], data, f).reshape(-1, 4) for f in (X, changed))
    assert np.abs(a - b)[:, 1].max() > 1e-3
    assert (np.abs(a - b)[:, 0].max() > 1e-5) == reaches


def test_unknown_parameter_is_an_error():
    with pytest.raises(TypeError, match="hiden"):
        make_adapter("lstm", FEATURES, hiden=8)


def test_tgcn_equals_upstream_for_one_feature():
    from accident_risk.models.tgcn.adapter import TGCNNet, upstream
    torch.manual_seed(0)
    ours, theirs = TGCNNet(CHAIN, 1, 8, 0.0).eval(), upstream.TGCN(CHAIN, 8).eval()
    theirs.tgcn_cell.load_state_dict(ours.cell.state_dict())
    x = torch.randn(3, 6, 4)
    hidden = theirs(x)                                           # [B, N, hidden]
    torch.testing.assert_close(ours(x.unsqueeze(-1)), ours.head(hidden).squeeze(-1))


def test_stgcn_wrapper_only_reorders_axes():
    from accident_risk.models.stgcn.adapter import STGCNNet, build_stgcn, models
    torch.manual_seed(0)
    net = STGCNNet(CHAIN, 5, 12, 0.0).eval()
    assert isinstance(net.net, models.STGCNChebGraphConv)
    x = torch.randn(2, 12, 4, 5)
    torch.testing.assert_close(net(x), net.net(x.permute(0, 3, 1, 2))[:, 0, 0])
    with pytest.raises(ValueError, match="window"):
        build_stgcn(CHAIN, 5, 9, 0.0)


@pytest.mark.parametrize("gates, reach", [("upstream", {1, 2, 3, 4}), ("district", {1, 2, 3})])
def test_tgcn_gates_belong_to_their_own_district(gates, reach):
    """One hour of a graph convolution inside a graph convolution reaches two borders: 1-2-3 on the chain 1-2-3-4.
    The published cell mixes up the districts and also reads district 4."""
    from accident_risk.models.tgcn.adapter import TGCNNet
    torch.manual_seed(0)
    net = TGCNNet(CHAIN, 5, 8, 0.0, gates).eval()
    x = torch.randn(1, 3, 4, 5, requires_grad=True)
    net(x)[0, 0].backward()
    seen = x.grad[0, -1].abs().sum(-1) > 0                                # last hour, input of every district
    assert {d for d, s in zip(DISTRICTS, seen) if s} == reach
