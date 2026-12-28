"""Phase 8: the 0.02 rule, stored models, ablation and missing sources, on a synthetic feature table."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

pytest.importorskip("xgboost")

from accident_risk import selection as sel  # noqa: E402
from accident_risk.common import load_config, write_json  # noqa: E402
from accident_risk.harness.adapters import make_adapter  # noqa: E402
from accident_risk.harness.significance import WeightedAP  # noqa: E402
from accident_risk.harness.store import load_model, save_model  # noqa: E402

GROUPS = {"calendar": ["hour", "dow", "is_weekend"],
          "history": ["crash_lag1", "crash_lag24", "crash_24h", "injury_24h", "crash_7d_mean", "injury_7d_mean"],
          "neighbours": ["neighbour_crash_24h", "neighbour_crash_7d_mean"],
          "traffic": ["speed_lag1", "speed_drop", "speed_imputed_share_lag1", "traffic_available"],
          "taxi": ["taxi_pickups_lag1", "taxi_pickups_24h"], "weather": ["w_rain", "w_is_wet"]}


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    c = load_config(base=tmp_path_factory.mktemp("p8"))
    c["harness"] = {**c["harness"],
                    "split": {"train": ["2022-01-01", "2022-06-30"], "val": ["2022-07-01", "2022-09-30"],
                              "test": ["2022-10-01", "2022-12-31"]},
                    "model_params": {"xgboost": {"rounds": 60, "patience": 10}}}
    c["selection"] = {**c["selection"], "tasks": [["any", 1]]}
    rng = np.random.default_rng(0)
    hours = pd.date_range("2022-01-01 06:00", "2023-01-01 05:00", freq="h", tz="UTC")
    df = pd.DataFrame({"district": np.tile(np.array([1, 2, 3], "int16"), len(hours)), "hour_utc": np.repeat(hours, 3)})
    local = df["hour_utc"].dt.tz_convert("America/Chicago")
    df["hour"], df["dow"] = local.dt.hour.astype("int8"), local.dt.day_of_week.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    for f in [f for g in list(GROUPS)[1:] for f in GROUPS[g]]:
        df[f] = rng.normal(size=len(df)).astype("float32")
    df["w_is_wet"] = (df["w_rain"] > 1).astype("int8")
    df["traffic_available"] = np.int8(1)
    p = 0.05 + 0.5 * df["hour"].between(15, 18) + 0.3 * (df["w_rain"] > 1)
    df["y_any_h1"] = pd.array(rng.random(len(df)) < p, dtype="Int8")
    c.paths.features.mkdir(parents=True)
    df.to_parquet(c.paths.features / "district_hour.parquet", index=False)
    write_json(c.paths.features / "feature_meta.json",
               {"version": 7, "sha256": "abc", "rows": len(df), "groups": GROUPS, "targets": ["y_any_h1"],
                "labels": [], "meta": ["district", "hour_utc"]})
    return c


def write_run(cfg, model, pr_auc, stamp="20260101T000000"):
    d = cfg.paths.harness / "runs" / f"{stamp}_{model}_any_h1"
    write_json(d / "summary.json", {"run_id": d.name, "name": f"{model}_any_h1", "test": {"pr_auc": pr_auc},
                                    "params": {"model": model, "target": "any", "horizon_h": 1},
                                    "folds": [{"pr_auc": pr_auc}], "cost": {"fit_seconds": 1.0}})


@pytest.mark.parametrize("deep, winner", [(0.6199, "xgboost"), (0.6201, "stgcn"), (0.55, "xgboost")])
def test_rule_needs_the_full_gain(cfg, deep, winner):
    for m, v in (("xgboost", 0.60), ("lstm", 0.59), ("tgcn", 0.59), ("stgcn", deep)):
        write_run(cfg, m, v)
    t = sel.apply_rule(cfg)
    assert t["selected"].tolist() == [winner]


@pytest.fixture(scope="module")
def trained(cfg):
    for m, v in (("xgboost", 0.60), ("lstm", 0.59), ("tgcn", 0.59), ("stgcn", 0.601)):
        write_run(cfg, m, v)
    return sel.train(cfg, use_mlflow=False)


def test_trained_model_is_stored_complete(cfg, trained):
    d = cfg.paths.trained_models / "xgboost_any_h1"
    assert sorted(f.name for f in d.iterdir()) == ["card.json", "model.ubj"]
    card = json.loads((d / "card.json").read_text())
    assert card["feature_table"]["sha256"] == "abc" and card["features"] == [f for g in GROUPS.values() for f in g]
    m = load_model(d)
    t = next(sel.load_tasks(cfg))
    pred = m.predict(t.test[0])
    stored = pd.read_parquet(cfg.paths.selection / "any_h1" / "predictions_test.parquet")
    np.testing.assert_array_equal(pred["p"], stored["p"])
    # the levels follow the frozen cuts
    assert (pred.loc[pred["level"] == "Critical", "p"] > card["risk_cuts"]["Critical"]).all()
    assert (pred.loc[pred["level"] == "Low", "p"] <= card["risk_cuts"]["Medium"]).all()
    assert card["scores"]["test"]["pr_auc"] == pytest.approx(average_precision_score(stored["y"], stored["p"]))


@pytest.fixture(scope="module")
def live(cfg, trained):
    return sel.train(cfg, use_mlflow=False, live=True)


def test_live_model_reads_only_what_is_known_in_time(cfg, trained, live):
    """Changing everything that is not known yet must not change a prediction; ordinary rows are refused."""
    from accident_risk.features import DELAYED, NOT_LIVE, live_features
    m = load_model(cfg.paths.trained_models / "xgboost_any_h1_live")
    assert m.card["live"] and not set(m.features) & {*NOT_LIVE, *DELAYED}
    assert {f"{c}_late" for c in DELAYED} <= set(m.features)
    df = pd.read_parquet(cfg.paths.features / "district_hour.parquet")
    t = df["hour_utc"].iloc[-1]
    p = m.predict(live_features(df, 72))["p"]
    changed = df.copy()
    known = [c for c in NOT_LIVE if c in df]
    changed[known] = changed[known].astype("float64") + 5
    recent = changed["hour_utc"] > t - pd.Timedelta(hours=72)
    changed.loc[recent, DELAYED] += 5
    np.testing.assert_array_equal(m.predict(live_features(changed, 72))["p"][df["hour_utc"] == t], p[df["hour_utc"] == t])
    late = changed["hour_utc"] == t - pd.Timedelta(hours=72)              # the newest value that is known does count
    changed.loc[late, DELAYED] += 5
    x = live_features(changed, 72)[df["hour_utc"] == t]
    np.testing.assert_allclose(x["crash_7d_mean_late"], df.loc[late, "crash_7d_mean"].to_numpy() + 5, rtol=1e-6)
    with pytest.raises(KeyError, match="live_features"):
        m.predict(df)
    with pytest.raises(KeyError, match="crash_7d_mean"):
        load_model(cfg.paths.trained_models / "xgboost_any_h1").predict(live_features(df, 72))


def test_live_features_need_a_complete_grid(cfg):
    from accident_risk.features import live_features
    df = pd.read_parquet(cfg.paths.features / "district_hour.parquet")
    with pytest.raises(ValueError, match="every hour"):
        live_features(df.drop(index=5), 72)
    with pytest.raises(ValueError, match="every hour"):
        live_features(df[df["hour_utc"] != df["hour_utc"].iloc[300]], 72)
    with pytest.raises(ValueError, match="every hour"):
        live_features(df.sort_values(["district", "hour_utc"]), 72)


@pytest.mark.parametrize("days_old", [2, 5, 9, 30])
def test_old_crash_data_use_the_newest_complete_week(cfg, days_old):
    """Rows long after the last complete hour take the values of that hour, never anything after it."""
    from accident_risk.features import live_features
    df = pd.read_parquet(cfg.paths.features / "district_hour.parquet").tail(3 * 24 * 60).reset_index(drop=True)
    hour = np.arange(len(df)) // 3
    df["crash_7d_mean"] = hour.astype("float32")                          # the value tells the row it came from
    df["crash_lag168"] = (hour - 168).astype("float32")                   # ... and the hour that was counted
    end = df["hour_utc"].iloc[-1]
    known = end - pd.Timedelta(days=days_old)
    x = live_features(df, 72, known)
    delay = max(72, 24 * days_old)
    assert (x["crash_7d_mean_late"].tail(3) == hour[-1] - delay).all()
    counted = hour[-1] - x["crash_lag168"].iloc[-1]                       # hours back
    assert counted % 168 == 0 and counted - 1 >= delay and counted - 168 - 1 < delay
    first = live_features(df, 72)                                         # rows before the gap do not change
    pd.testing.assert_frame_equal(first[df["hour_utc"] <= known], x[df["hour_utc"] <= known])


def test_changed_weights_and_missing_columns_are_refused(cfg, trained, tmp_path):
    src = cfg.paths.trained_models / "xgboost_any_h1"
    for f in src.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    X = next(sel.load_tasks(cfg)).test[0]
    with pytest.raises(KeyError, match="speed_lag1"):
        load_model(tmp_path).predict(X.drop(columns="speed_lag1"))
    with open(tmp_path / "model.ubj", "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="hash"):
        load_model(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nothing")


def test_models_without_storage_say_so(tmp_path):
    with pytest.raises(NotImplementedError, match="prior"):
        save_model(tmp_path, make_adapter("prior"), {})


def test_ablation_finds_the_group_that_matters_and_continues(cfg, trained):
    t = sel.ablate(cfg, reps=30).set_index("dropped")
    assert set(t.index) == set(GROUPS)
    assert t["test_change"].idxmin() == "calendar" and t.loc["calendar", "ci_high"] < 0
    assert t.loc["weather", "test_change"] < -0.01 < t.loc["taxi", "test_change"]
    f = cfg.paths.selection / "ablation.csv"
    before = pd.read_csv(f)
    before[before["dropped"] != "taxi"].to_csv(f, index=False)           # as if it had been interrupted
    again = sel.ablate(cfg, reps=30)
    assert sorted(again["dropped"]) == sorted(GROUPS)
    assert again.set_index("dropped").loc["taxi", "test_pr_auc"] == pytest.approx(t.loc["taxi", "test_pr_auc"])


def test_outage_hides_only_what_the_scenario_says(cfg, trained, live):
    X = next(sel.load_tasks(cfg)).test[0]
    late = sel._degrade(X, "crash reports 3 days late")
    assert late["crash_24h"].isna().all() and late["w_rain"].equals(X["w_rain"])
    k = 3 * sel.DELAY_H                                                   # three districts per hour
    np.testing.assert_array_equal(late["crash_7d_mean"].to_numpy()[k:], X["crash_7d_mean"].to_numpy()[:-k])
    assert not X["crash_24h"].isna().any()                                # the input is not changed
    today = sel._degrade(X, sel.LIVE)
    assert today[["crash_24h", "speed_lag1", "taxi_pickups_24h"]].isna().all().all() and not today["traffic_available"].any()
    t = sel.outage(cfg, reps=30)
    stored = t[t["model"] == "stored"].set_index("scenario")
    assert set(stored.index) == {"everything on time", *sel.SCENARIOS} and stored.loc["everything on time", "test_change"] == 0
    assert stored["test_change"].idxmin() == "no weather forecast"
    assert t.loc[t["model"] != "stored", "scenario"].tolist() == [sel.LIVE]
    assert len(sel.outage(cfg, reps=30)) == len(t)                        # a second call replaces the rows


def test_weighted_average_precision_equals_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), rng.random(500).round(2)              # rounded: many equal scores
    ap = WeightedAP(y, p)
    for _ in range(20):
        w = rng.integers(0, 4, 500)
        assert ap(w) == pytest.approx(average_precision_score(y, p, sample_weight=w), abs=1e-12)


# --------------------------------------------------------------------------- the models in the repository
REAL = load_config()
STORED = sorted(REAL.paths.trained_models.glob("*/card.json"))


@pytest.mark.parametrize("card", STORED, ids=lambda f: f.parent.name)
def test_repository_model_loads_and_predicts_with_everything_missing(card):
    m = load_model(card.parent)
    out = m.predict(pd.DataFrame(np.nan, index=range(2), columns=m.features))
    assert out["p"].between(0, 1).all() and set(out) == {"p", "level", "alert"}


@pytest.mark.data
@pytest.mark.parametrize("card", STORED, ids=lambda f: f.parent.name)
def test_repository_model_reproduces_its_card(card):
    """The scores in the card are those of this file on the feature table it names."""
    f = REAL.paths.features / "district_hour.parquet"
    m = load_model(card.parent)
    c, meta = m.card, json.loads((f.parent / "feature_meta.json").read_text()) if f.exists() else {}
    if meta.get("sha256") != c["feature_table"]["sha256"]:
        pytest.skip("the feature table of this model is not here")
    tz = REAL["city"]["timezone"]
    a, b = (pd.Timestamp(d, tz=tz) for d in c["split"]["test"])
    end = b + pd.Timedelta(days=1) - pd.Timedelta(hours=c["horizon_h"])
    delay = c.get("crash_delay_hours", 0)
    y = f"y_{c['target']}_h{c['horizon_h']}"
    X = pd.read_parquet(f, filters=[("hour_utc", ">=", a - pd.Timedelta(hours=delay)), ("hour_utc", "<=", end)])
    if c.get("live"):
        from accident_risk.features import live_features
        X = live_features(X, delay)
    X = X[X["hour_utc"] >= a]
    assert len(X) == c["scores"]["test"]["n"]
    assert average_precision_score(X[y].astype(int), m.predict(X)["p"]) == pytest.approx(c["scores"]["test"]["pr_auc"], abs=1e-9)
