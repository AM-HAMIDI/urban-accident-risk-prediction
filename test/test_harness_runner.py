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
    out = cfg_dir = c.paths.features
    cfg_dir.mkdir(parents=True)
    df.to_parquet(out / "district_hour.parquet", index=False)
    write_json(out / "feature_meta.json", {"version": 1, "groups": {"calendar": ["hour", "dow", "is_weekend"],
                                                                    "weather": ["w_is_wet"], "other": ["x1"]},
                                           "targets": ["y_any_h1"], "labels": ["n_any"],
                                           "meta": ["district", "hour_utc"]})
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
    for f in ("pr_curves_any_h1.png", "risk_levels_any_h1.png", "district_pr_auc_any_h1.png"):
        assert (cfg.paths.harness / "figures" / f).exists()
