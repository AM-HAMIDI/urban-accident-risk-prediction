"""End to end: a synthetic feature table through the runner, local and MLflow tracking."""
import json

import numpy as np
import pandas as pd
import pytest

from accident_risk.common import load_config, write_json
from accident_risk.harness.runner import run_experiment


@pytest.fixture
def cfg(tmp_path):
    c = load_config(base=tmp_path)
    c["harness"] = {**c["harness"],
                    "split": {"train": ["2022-01-01", "2022-06-30"], "val": ["2022-07-01", "2022-09-30"],
                              "test": ["2022-10-01", "2022-12-31"]},
                    "rolling_folds": [{"train": ["2022-01-01", "2022-03-31"], "val": ["2022-04-01", "2022-06-30"]},
                                      {"train": ["2022-01-01", "2022-06-30"], "val": ["2022-07-01", "2022-09-30"]}],
                    "tracking": {"mlflow": False, "uri": "sqlite:///mlruns/mlflow.db",
                                 "artifacts": "mlruns/artifacts", "experiment": "test"}}
    rng = np.random.default_rng(0)
    hours = pd.date_range("2022-01-01 06:00", "2023-01-01 05:00", freq="h", tz="UTC")
    D = [1, 2, 3]
    df = pd.DataFrame({"district": np.tile(np.array(D, dtype="int16"), len(hours)),
                       "hour_utc": np.repeat(hours, len(D))})
    local = df["hour_utc"].dt.tz_convert("America/Chicago")
    df["hour"], df["dow"] = local.dt.hour.astype("int8"), local.dt.day_of_week.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["w_is_wet"] = (rng.random(len(df)) < 0.2).astype("int8")
    df["x1"] = rng.normal(size=len(df)).astype("float32")
    p = 0.05 + 0.1 * (df["district"] == 3) + 0.3 * df["hour"].between(16, 18) + 0.1 * df["w_is_wet"]
    df["n_any"] = (rng.random(len(df)) < p).astype("int16")
    df["y_any_h1"] = pd.array(df["n_any"] > 0, dtype="Int8")
    ahead = df.groupby("district")["n_any"].transform(lambda s: s[::-1].rolling(3).max()[::-1])
    df["y_any_h3"] = pd.array(ahead, dtype="Float64").astype("Int8")
    out = cfg_dir = c.paths.features
    cfg_dir.mkdir(parents=True)
    df.to_parquet(out / "district_hour.parquet", index=False)
    write_json(out / "feature_meta.json", {"version": 1, "groups": {"calendar": ["hour", "dow", "is_weekend"],
                                                                    "weather": ["w_is_wet"], "other": ["x1"]},
                                           "targets": ["y_any_h1", "y_any_h3"], "labels": ["n_any"],
                                           "meta": ["district", "hour_utc"]})
    c.paths.clean.mkdir(parents=True)                                    # 1 - 2 - 3, each border listed once
    pd.DataFrame({"district": [1, 2], "neighbour": [2, 3]}).to_parquet(c.paths.clean / "district_adjacency.parquet")
    return c


def test_run_writes_complete_local_run(cfg):
    s = run_experiment(cfg, "historical_rate", "any", 1, folds=True)
    run_dir = cfg.paths.harness / "runs" / s["run_id"]
    for f in ("params.json", "summary.json", "levels_val.csv", "levels_test.csv", "breakdown_test.csv",
              "pr_curve_test.json", "folds.csv"):
        assert (run_dir / f).exists(), f
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["test"]["pr_auc"] > summary["test"]["base_rate"]       # learns the hour / district signal
    assert summary["test"]["threshold"] == summary["threshold"]             # threshold from validation
    assert len(summary["folds"]) == 2
    # h = 1: the window [t, t+1) always fits its period, so every row is used exactly once
    assert summary["params"]["rows_train"] + summary["params"]["rows_val"] + summary["params"]["rows_test"] \
        == 3 * 8760


def test_reference_models_ranked_as_expected(cfg):
    prior = run_experiment(cfg, "prior", "any", 1)["test"]
    hist = run_experiment(cfg, "historical_rate", "any", 1)["test"]
    assert prior["pr_auc"] == pytest.approx(prior["base_rate"], rel=0.05)   # no information
    assert hist["pr_auc"] > prior["pr_auc"]


def test_drop_feature_group(cfg):
    s = run_experiment(cfg, "prior", "any", 1, drop_groups=["weather"])
    assert s["params"]["n_features"] == 4 and s["params"]["dropped_groups"] == ["weather"]


def test_mlflow_tracking(cfg):
    pytest.importorskip("mlflow")
    s = run_experiment(cfg, "district_rate", "any", 1, use_mlflow=True)
    import mlflow
    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == 1 and runs.loc[0, "metrics.test_pr_auc"] == pytest.approx(s["test"]["pr_auc"])
    assert (cfg.paths.root.parent / "mlruns" / "mlflow.db").exists()


def test_report_over_runs(cfg):
    from accident_risk.harness.report import make_report
    for m in ("prior", "historical_rate"):
        run_experiment(cfg, m, "any", 1)
    run_experiment(cfg, "prior", "any", 1)  # re-run: only the latest counts
    md = make_report(cfg)
    t = pd.read_csv(cfg.paths.harness / "comparison.csv")
    assert len(t) == 2 and t.iloc[0]["model"] == "historical_rate"   # sorted by test PR-AUC
    assert "historical_rate" in md.read_text()
    for f in ("pr_curves_any_h1.png", "risk_levels_any_h1.png", "district_pr_auc_any_h1.png",
              "reliability_any_h1.png"):
        assert (cfg.paths.harness / "figures" / f).exists()


def test_report_accepts_runs_without_calibration_table(cfg):
    from accident_risk.harness.report import make_report
    s = run_experiment(cfg, "prior", "any", 1)
    (cfg.paths.harness / "runs" / s["run_id"] / "calibration_test.csv").unlink()
    make_report(cfg)
    assert not (cfg.paths.harness / "figures" / "reliability_any_h1.png").exists()


def test_every_model_keeps_its_own_look():
    from accident_risk.harness.report import STYLES, style
    names = [*STYLES, "new_a", "new_b"]
    looks = {m: style(m, names) for m in names}
    assert len({tuple(v.values()) for v in looks.values()}) == len(names)
    assert style("lstm", ["lstm"]) == looks["lstm"]                      # independent of the other models


def test_graph_is_symmetric(cfg):
    from accident_risk.harness.runner import load_graph
    districts, a = load_graph(cfg)
    assert districts == [1, 2, 3]
    np.testing.assert_array_equal(a, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])


SMALL = {"window": 10, "epochs": 2, "batch_size": 64, "lr": 5e-3, "hours_per_epoch": 1500}


@pytest.mark.parametrize("model, horizon", [("lstm", 1), ("tgcn", 3), ("stgcn", 1)])
def test_sequence_models_run_with_folds_and_history(cfg, monkeypatch, model, horizon):
    """The look-back window is filled with the hours just before validation, test and every fold."""
    pytest.importorskip("torch")
    from accident_risk.models.sequence import SequenceAdapter
    calls, original, fit = [], SequenceAdapter.predict_proba, SequenceAdapter.fit

    def spy(self, X):
        calls.append((self.history_, X))
        return original(self, X)

    def fit_spy(self, X, y, X_val=None, y_val=None):
        if X_val is not None:
            calls.append((self.history_, X_val))                         # early stopping reads validation windows
        return fit(self, X, y, X_val, y_val)

    monkeypatch.setattr(SequenceAdapter, "predict_proba", spy)
    monkeypatch.setattr(SequenceAdapter, "fit", fit_spy)
    s = run_experiment(cfg, model, "any", horizon, SMALL, folds=True)
    assert s["test"]["pr_auc"] > 1.05 * s["test"]["base_rate"]
    assert len(s["folds"]) == 2 and all(0 < f["pr_auc"] <= 1 for f in s["folds"])
    assert len(calls) == 1 + 2 + 2                                       # fit, val + test, two folds
    table = pd.read_parquet(cfg.paths.features / "district_hour.parquet")
    for history, X in calls:
        first = X["hour_utc"].iloc[0]
        assert not [c for c in history if c.startswith(("y_", "n_"))]     # no labels
        before = table[(table["hour_utc"] < first) & (table["hour_utc"] >= first - pd.Timedelta(hours=9))]
        assert len(before) == 9 * 3
        pd.testing.assert_frame_equal(history, before[list(history)].reset_index(drop=True))
    run_dir = cfg.paths.harness / "runs" / s["run_id"]
    assert (run_dir / "training_log.csv").exists() and (run_dir / "predictions_test.parquet").exists()


def test_model_params_come_from_the_config(cfg):
    cfg["harness"]["model_params"] = {"historical_rate": {"prior_strength": 5.0}}
    assert run_experiment(cfg, "historical_rate", "any", 1)["params"]["param_prior_strength"] == 5.0
    s = run_experiment(cfg, "historical_rate", "any", 1, {"prior_strength": 7.0})     # the call wins
    assert s["params"]["param_prior_strength"] == 7.0


def test_tuning_never_reads_the_test_year(cfg, monkeypatch):
    pytest.importorskip("xgboost")
    from accident_risk.models.xgboost import tune as module
    a = module.tune(cfg, "any", 1, trials=2, train_from="2022-01-01")
    path = cfg.paths.features / "district_hour.parquet"
    df = pd.read_parquet(path)
    late = df["hour_utc"] >= "2022-10-01 05:00"                          # local start of the test period
    df.loc[late, "y_any_h1"], df.loc[late, "x1"] = 1, 99.0
    df.to_parquet(path, index=False)
    assert module.tune(cfg, "any", 1, trials=2, train_from="2022-01-01") == a


def test_search_scores_like_a_run_and_never_reads_the_test_year(cfg):
    pytest.importorskip("torch")
    from accident_risk.models.search import search
    setting = {"window": 4, "epochs": 2, "hours_per_epoch": 500, "hidden": 8}
    a = search(cfg, "lstm", [setting])
    s = run_experiment(cfg, "lstm", "any", 1, setting)
    assert a.loc[0, "val_pr_auc"] == pytest.approx(s["val"]["pr_auc"], abs=1e-6)
    path = cfg.paths.features / "district_hour.parquet"
    df = pd.read_parquet(path)
    late = df["hour_utc"] >= "2022-10-01 05:00"
    df.loc[late, "y_any_h1"], df.loc[late, "x1"] = 1, 99.0
    df.to_parquet(path, index=False)
    assert search(cfg, "lstm", [setting]).loc[0, "val_pr_auc"] == a.loc[0, "val_pr_auc"]
    assert len(pd.read_csv(cfg.paths.harness / "search" / "lstm.csv")) == 2          # every setting is kept


def test_compare_writes_a_table_the_report_shows(cfg):
    from accident_risk.harness.report import make_report
    from accident_risk.harness.significance import compare
    for m in ("prior", "historical_rate"):
        run_experiment(cfg, m, "any", 1)
    t = compare(cfg, "prior", reps=30)
    assert len(t) == 1 and t.loc[0, "model"] == "historical_rate" and t.loc[0, "ci_low"] > 0
    assert "Is the difference real?" in make_report(cfg).read_text()
    run_experiment(cfg, "prior", "any", 1)                               # the stored comparison is now out of date
    assert "Is the difference real?" not in make_report(cfg).read_text()
    assert compare(cfg, "xgboost", reps=5).empty                         # no such reference run
