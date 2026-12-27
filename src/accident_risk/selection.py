"""Phase 8: choose the model, train it, store it, and check what it depends on.

``apply_rule``   the rule fixed in the design document, on the logged harness runs
``train``        fit the selected model per task, evaluate, store it in ``trained_models/`` and register it in MLflow;
                 with ``live=True`` the version for live use, which only reads what is known in time
``ablate``       refit without one feature group at a time
``tgcn_gates``   does T-GCN win once a defect of its published code is corrected?
``outage``       the stored model when a live source is late or missing
``cost``         size, fit time and time per request of every model

Everything is written to ``reports/selection/``. ``selection_report.py`` draws the figures and LaTeX tables.
"""
from __future__ import annotations

import platform
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOG, Config
from .features import META, live_feature_list, live_features
from .harness.evaluate import assign_levels, binary_metrics, breakdown, evaluate
from .harness.report import latest_runs
from .harness.runner import _build, _history, _xy, feature_list, load_harness_frame
from .harness.significance import paired_bootstrap
from .harness.split import main_split
from .harness.store import load_model, save_model


def tasks(cfg: Config) -> list[tuple[str, int]]:
    return [(t, int(h)) for t, h in cfg["selection"]["tasks"]]


def task_name(target: str, horizon: int) -> str:
    return f"{target}_h{horizon}"


def _out(cfg: Config):
    cfg.paths.selection.mkdir(parents=True, exist_ok=True)
    return cfg.paths.selection


# --------------------------------------------------------------------------- the rule
def apply_rule(cfg: Config) -> pd.DataFrame:
    """Best challenger against the baseline on the test year. The challenger needs a lead of ``min_gain``;
    otherwise the simpler baseline is selected. The folds and the bootstrap interval are shown, not used."""
    s = cfg["selection"]
    runs = {r["name"]: r for r in latest_runs(cfg)}
    f = cfg.paths.harness / "significance.csv"
    sig = pd.read_csv(f).set_index("run_id") if f.exists() else pd.DataFrame()
    rows = []
    for target, h in tasks(cfg):
        name = task_name(target, h)
        base = runs[f"{s['baseline']}_{name}"]
        rivals = [runs[f"{m}_{name}"] for m in s["challengers"] if f"{m}_{name}" in runs]
        best = max(rivals, key=lambda r: r["test"]["pr_auc"])
        gain = best["test"]["pr_auc"] - base["test"]["pr_auc"]
        folds = [a["pr_auc"] - b["pr_auc"] for a, b in zip(best.get("folds") or [], base.get("folds") or [])]
        ci = sig.loc[best["run_id"]] if best["run_id"] in sig.index else {}
        rows.append({"target": target, "horizon_h": h, "baseline": s["baseline"],
                     "baseline_pr_auc": base["test"]["pr_auc"], "challenger": best["params"]["model"],
                     "challenger_pr_auc": best["test"]["pr_auc"], "gain": gain,
                     "ci_low": ci.get("ci_low", np.nan), "ci_high": ci.get("ci_high", np.nan),
                     "largest_fold_gain": max(folds) if folds else np.nan, "required_gain": s["min_gain"],
                     "selected": best["params"]["model"] if gain >= s["min_gain"] else s["baseline"],
                     "baseline_run": base["run_id"], "challenger_run": best["run_id"]})
    t = pd.DataFrame(rows)
    t.to_csv(_out(cfg) / "decision.csv", index=False)
    return t


# --------------------------------------------------------------------------- data of one task
@dataclass
class Task:
    target: str
    horizon: int
    features: list[str]
    train: tuple
    val: tuple
    test: tuple
    meta: dict
    before: dict                                 # feature rows of the day before the validation and the test year

    @property
    def name(self) -> str:
        return task_name(self.target, self.horizon)


def load_tasks(cfg: Config, only: list[tuple[str, int]] | None = None, live: bool = False):
    """Yield the rows of one task after the other. The table is read once and released before the last task.
    ``live`` gives the rows as a live system can fill them (:func:`accident_risk.features.live_features`)."""
    todo = only or tasks(cfg)
    df, meta = load_harness_frame(cfg, [f"y_{t}_h{h}" for t, h in todo])
    feats = feature_list(meta)
    if live:
        df, feats = live_features(df, int(cfg["features"]["crash_delay_hours"])), live_feature_list(feats)
    cols = list(dict.fromkeys(META + feats))
    for i, (target, h) in enumerate(todo, 1):
        masks = main_split(cfg).masks(df["hour_utc"], h, cfg["city"]["timezone"])
        task = Task(target, h, feats, *(_xy(df, masks[k], cols, f"y_{target}_h{h}") for k in ("train", "val", "test")),
                    meta, {k: _history(df, masks[k], cols, 24) for k in ("val", "test")})
        if i == len(todo):
            del df
        yield task


def _frame(X: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"district": X["district"], "hour_utc": X["hour_utc"], "y": y, "p": np.asarray(p, "float64")})


# --------------------------------------------------------------------------- train and store
def train(cfg: Config, use_mlflow: bool = True, live: bool = False) -> pd.DataFrame:
    """The stored model is the evaluated one: trained on the training years, stopped early and cut into risk levels
    on the validation year, scored on the test year. It is reloaded from disk and must predict the same.

    ``live`` trains the version for live use (``<name>_live``): same settings, periods and rows, but only features that
    are known in time. Its scores are those of late data and are compared with the ordinary stored model."""
    decision = apply_rule(cfg).set_index(["target", "horizon_h"])
    runs = {r["run_id"]: r for r in latest_runs(cfg)}
    suffix, rows = "_live" if live else "", []
    for t in load_tasks(cfg, live=live):
        d = decision.loc[(t.target, t.horizon)]
        model = d["selected"]
        params = (cfg["harness"].get("model_params") or {}).get(model, {})
        a = _build(cfg, model, t.features, params)
        t0 = time.perf_counter()
        a.fit(*t.train, *t.val)
        fit_s = time.perf_counter() - t0
        (Xva, yva), (Xte, yte) = t.val, t.test
        p_val, p_test = a.predict_proba(Xva), a.predict_proba(Xte)
        ev = evaluate(yva, p_val, yte, p_test, Xte, cfg["harness"]["risk_levels"])
        earlier = runs[d["baseline_run"] if model == d["baseline"] else d["challenger_run"]]
        directory = cfg.paths.trained_models / f"{model}_{t.name}{suffix}"
        card = save_model(directory, a, {
            "name": directory.name, "live": live, "target": t.target, "horizon_h": t.horizon,
            "meaning": f"p = probability of at least one {'injury ' if t.target == 'injury' else ''}crash in the "
                       f"district within the next {t.horizon} h",
            "threshold": ev["threshold"], "risk_cuts": ev["risk_cuts"], "split": main_split(cfg).periods,
            "scores": {"validation": ev["val"], "test": ev["test"]},
            "feature_table": {k: t.meta.get(k) for k in ("version", "sha256", "rows", "built_at")},
            "trained_on": {"python": platform.python_version(), "libraries": _versions(), "fit_seconds": round(fit_s, 1)},
            **({"crash_delay_hours": int(cfg["features"]["crash_delay_hours"])} if live
               else {"evaluated_run": earlier["run_id"]})})
        if not np.array_equal(load_model(directory).predict(Xte)["p"].to_numpy(), p_test):
            raise RuntimeError(f"{directory} does not predict the same after loading")
        out = _out(cfg) / f"{t.name}{suffix}"
        out.mkdir(exist_ok=True)
        _frame(Xte, yte, p_test).to_parquet(out / "predictions_test.parquet", index=False)
        for k in ("levels_test", "breakdown_test", "calibration_test"):
            ev[k].to_csv(out / f"{k}.csv", index=False)
        month = Xte["hour_utc"].dt.tz_convert(cfg["city"]["timezone"]).dt.month
        breakdown(Xte, yte, p_test, ev["threshold"], {"month": month}).to_csv(out / "months_test.csv", index=False)
        a.tables(Xva)["shap_importance"].to_csv(out / "shap_importance.csv", index=False)
        version = _register(cfg, directory, card, ev) if use_mlflow else None
        rows.append({"name": card["name"], "trees": card["state"].get("trees"), "fit_seconds": round(fit_s, 1),
                     "size_kb": round(sum(f["bytes"] for f in card["files"].values()) / 1024),
                     "test_pr_auc": ev["test"]["pr_auc"], "evaluated_run_pr_auc": earlier["test"]["pr_auc"],
                     "difference": ev["test"]["pr_auc"] - earlier["test"]["pr_auc"],
                     "test_roc_auc": ev["test"]["roc_auc"],
                     "test_brier": ev["test"]["brier"], "threshold": ev["threshold"],
                     **{f"cut_{k}": v for k, v in ev["risk_cuts"].items()}, "mlflow_version": version})
        LOG.info("stored %s: test PR-AUC %.4f (evaluated run, data on time: %.4f), %d KB", card["name"],
                 ev["test"]["pr_auc"], earlier["test"]["pr_auc"], rows[-1]["size_kb"])
        pd.DataFrame(rows).to_csv(_out(cfg) / f"stored_models{suffix}.csv", index=False)
    return pd.DataFrame(rows)


def _versions() -> dict:
    import sklearn
    import xgboost
    return {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__}


def _register(cfg: Config, directory, card: dict, ev: dict) -> int | None:
    """Log the stored directory to MLflow and give the new version the alias ``production``. The registry is local
    to this machine; ``trained_models/`` is the copy that travels with the repository."""
    from .harness.tracking import RunLogger
    with tempfile.TemporaryDirectory() as tmp:                   # not a harness run, so nothing goes to harness/runs
        log = RunLogger(cfg, card["name"], {"model": card["model"], "target": card["target"],
                                            "horizon_h": card["horizon_h"],
                                            **{f"param_{k}": v for k, v in card["params"].items()}},
                        tags={"phase": "P8", "stored_model": card["name"]}, use_mlflow=True, directory=Path(tmp))
    if log.mlflow is None:
        return None
    try:
        log.log_metrics(ev["val"], "val_")
        log.log_metrics(ev["test"], "test_")
        log.mlflow.log_artifacts(str(directory), "model")
        client, name = log.mlflow.MlflowClient(), f"accident-risk-{card['name']}"
        if not client.search_registered_models(f"name = '{name}'"):
            client.create_registered_model(name)
        run = log.mlflow_run.info
        v = client.create_model_version(name, source=f"{run.artifact_uri}/model", run_id=run.run_id)
        client.set_registered_model_alias(name, "production", v.version)
        return int(v.version)
    except Exception as exc:  # noqa: BLE001 – the stored directory is complete without MLflow
        LOG.warning("MLflow registration failed (%s); the model is stored in %s", exc, directory)
        return None
    finally:
        log.mlflow.end_run()


# --------------------------------------------------------------------------- ablation
def ablate(cfg: Config, only: list[tuple[str, int]] | None = None, reps: int = 200) -> pd.DataFrame:
    """Refit the baseline without one feature group at a time. Finished rows of the same feature table are kept,
    so an interrupted run continues."""
    model = cfg["selection"]["baseline"]
    params = (cfg["harness"].get("model_params") or {}).get(model, {})
    f = _out(cfg) / "ablation.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["target", "horizon_h", "dropped", "features_sha256"])
    for t in load_tasks(cfg, only):
        sha = str(t.meta.get("sha256"))
        have = set(done.query("target == @t.target and horizon_h == @t.horizon and features_sha256 == @sha")["dropped"])
        if set(t.meta["groups"]) <= have:
            continue
        full = None
        for group in [None, *t.meta["groups"]]:
            if group in have:
                continue
            feats = feature_list(t.meta, drop_groups=[group] if group else [])
            a = _build(cfg, model, feats, params).fit(*t.train, *t.val)
            p_val, p = a.predict_proba(t.val[0]), a.predict_proba(t.test[0])
            fr, val = _frame(*t.test, p), binary_metrics(t.val[1], p_val)["pr_auc"]
            if group is None:
                full, full_val = fr, val
                continue
            b = paired_bootstrap(fr, full, reps)
            row = {"target": t.target, "horizon_h": t.horizon, "dropped": group,
                   "n_features": len(feats), "val_pr_auc": val, "val_change": val - full_val,
                   "test_pr_auc": b["pr_auc_a"], "test_change": b["difference"], "ci_low": b["ci_low"],
                   "ci_high": b["ci_high"], "features_sha256": sha}
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True) if len(done) else pd.DataFrame([row])
            done.to_csv(f, index=False)
            LOG.info("ablation %s without %s: test %+.4f", t.name, group, b["difference"])
    return done


# --------------------------------------------------------------------------- T-GCN with corrected gates
def tgcn_gates(cfg: Config, only: list[tuple[str, int]] | None = None, reps: int = 200) -> pd.DataFrame:
    """T-GCN with the gates split per district (see ``models/tgcn/adapter.py``), same settings and seed as the logged
    run of the published code. Compared with the stored baseline model on the same test rows."""
    base = cfg["selection"]["baseline"]
    params = {**(cfg["harness"].get("model_params") or {}).get("tgcn", {}), "gates": "district"}
    runs = {r["name"]: r for r in latest_runs(cfg)}
    f = _out(cfg) / "tgcn_gates.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["target", "horizon_h"])
    have = set(zip(done["target"], done["horizon_h"]))
    todo = [x for x in (only or tasks(cfg)) if x not in have]
    if not todo:
        return done
    for t in load_tasks(cfg, todo):
        a = _build(cfg, "tgcn", t.features, params)
        a.set_history(t.before["val"])
        a.fit(*t.train, *t.val)
        p_val = a.predict_proba(t.val[0])
        a.set_history(t.before["test"])
        p = a.predict_proba(t.test[0])
        ref = pd.read_parquet(_out(cfg) / t.name / "predictions_test.parquet")
        b, published = paired_bootstrap(_frame(*t.test, p), ref, reps), runs[f"tgcn_{t.name}"]
        row = {"target": t.target, "horizon_h": t.horizon, "published_val": published["val"]["pr_auc"],
               "published_test": published["test"]["pr_auc"], "corrected_val": binary_metrics(t.val[1], p_val)["pr_auc"],
               "corrected_test": b["pr_auc_a"], f"{base}_test": b["pr_auc_b"], "gain": b["difference"],
               "ci_low": b["ci_low"], "ci_high": b["ci_high"], "best_epoch": a.get_params()["best_epoch"]}
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True) if len(done) else pd.DataFrame([row])
        done.to_csv(f, index=False)
        LOG.info("T-GCN, corrected gates, %s: test %.4f (published code %.4f)", t.name, b["pr_auc_a"],
                 published["test"]["pr_auc"])
    return done


# --------------------------------------------------------------------------- late or missing sources
DELAY_H = 72
LIVE = "all three late, as today"
SCENARIOS = {
    "traffic feed down": "current speeds missing, typical speed known",
    "taxi feed late": "recent pickups missing, typical pickups known",
    f"crash reports {DELAY_H // 24} days late": "counts of the last 24 h missing, 7-day means 3 days old",
    LIVE: "the three situations above together",
    "no weather forecast": "all weather values missing",
}


def _degrade(X: pd.DataFrame, scenario: str) -> pd.DataFrame:
    X = X.copy()
    nan = []
    if scenario == LIVE or scenario.startswith("traffic"):
        nan += ["speed_lag1", "speed_drop", "speed_imputed_share_lag1"]
        X["traffic_available"] = np.int8(0)
    if scenario == LIVE or scenario.startswith("taxi"):
        nan += ["taxi_pickups_lag1", "taxi_pickups_24h"]
    if scenario == LIVE or scenario.startswith("crash"):
        nan += ["crash_lag1", "crash_lag24", "crash_24h", "injury_24h", "neighbour_crash_24h"]
        old = ["crash_7d_mean", "injury_7d_mean", "neighbour_crash_7d_mean"]
        X[old] = X.groupby("district")[old].shift(DELAY_H)
    if scenario.startswith("no weather"):
        nan += [c for c in X if c.startswith("w_") and c not in ("w_is_wet", "w_imputed")]
        X["w_is_wet"] = np.int8(0)                      # what the feature module writes when the value is missing
    X[nan] = np.float32(np.nan)
    return X


def outage(cfg: Config, only: list[tuple[str, int]] | None = None, reps: int = 200) -> pd.DataFrame:
    """Test year scored while a source is late or missing for the whole year: by the stored model, and for the
    situation of today also by the stored live model (from the predictions that ``train(live=True)`` wrote)."""
    base = cfg["selection"]["baseline"]
    f = _out(cfg) / "outage.csv"
    rows = []
    for t in load_tasks(cfg, only):
        m = load_model(cfg.paths.trained_models / f"{base}_{t.name}")
        X, y = t.test
        full = m.predict(X)

        def add(scenario, model, p, cuts, meaning):
            b = paired_bootstrap(_frame(X, y, p), _frame(X, y, full["p"]), reps)
            rows.append({"target": t.target, "horizon_h": t.horizon, "scenario": scenario, "model": model,
                         "meaning": meaning, "test_pr_auc": b["pr_auc_a"], "test_change": b["difference"],
                         "ci_low": b["ci_low"], "ci_high": b["ci_high"], "brier": binary_metrics(y, p)["brier"],
                         "mean_predicted": float(np.mean(p)), "observed": float(y.mean()),
                         "critical_share": float((assign_levels(p, cuts) == 3).mean())})

        add("everything on time", "stored", full["p"].to_numpy(), m.cuts, "as evaluated")
        for s, meaning in SCENARIOS.items():
            add(s, "stored", m.predict(_degrade(X, s))["p"].to_numpy(), m.cuts, meaning)
        live = load_model(cfg.paths.trained_models / f"{base}_{t.name}_live")
        pred = pd.read_parquet(_out(cfg) / f"{t.name}_live" / "predictions_test.parquet")
        if not (pred[["district", "hour_utc"]].to_numpy() == X[["district", "hour_utc"]].to_numpy()).all():
            raise ValueError(f"the stored predictions of {live.card['name']} belong to other rows")
        add(LIVE, "live", pred["p"].to_numpy(), live.cuts, "the live model, which only reads what is known in time")
        LOG.info("outage %s: today, stored %+.4f, live model %+.4f", t.name, rows[-3]["test_change"],
                 rows[-1]["test_change"])
        new = pd.DataFrame(rows)
        if f.exists():                                          # keep the tasks that are not part of this call
            old = pd.read_csv(f)
            done = set(zip(new["target"], new["horizon_h"]))
            old = old[[k not in done for k in zip(old["target"], old["horizon_h"])]]
            new = pd.concat([old, new], ignore_index=True) if len(old) else new
        new.to_csv(f, index=False)
    return pd.read_csv(f)


# --------------------------------------------------------------------------- cost
def cost(cfg: Config, repeats: int = 60) -> pd.DataFrame:
    """Time to score one hour of all districts (one API request), measured here on one thread. The networks are
    fitted for a moment on a few weeks only: the time per request depends on their shape, not on their weights.
    Fit times come from the logged runs."""
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    target, h = tasks(cfg)[0]
    df, meta = load_harness_frame(cfg, [f"y_{target}_h{h}"])
    feats = feature_list(meta)
    cols, ycol = list(dict.fromkeys(META + feats)), f"y_{target}_h{h}"
    n = df["district"].nunique()
    df = df[df["hour_utc"] >= pd.Timestamp("2023-10-01", tz="UTC")].reset_index(drop=True)
    hour = np.arange(len(df)) // n
    small, val = _xy(df, hour < 1440, cols, ycol), _xy(df, (hour >= 1464) & (hour < 1800), cols, ycol)
    one = hour == 1900
    x1 = df.loc[one, cols].reset_index(drop=True)
    runs = {r["name"]: r for r in latest_runs(cfg)}
    rows = []
    for model in ["logistic_regression", cfg["selection"]["baseline"], *cfg["selection"]["challengers"]]:
        name = f"{model}_{task_name(target, h)}"
        stored = cfg.paths.trained_models / name
        params = (cfg["harness"].get("model_params") or {}).get(model, {})
        if stored.exists():
            m = load_model(stored)
            a, size = m.adapter, sum(f["bytes"] for f in m.card["files"].values())
            a.booster_.set_param({"nthread": 1})
        else:
            fast = {"epochs": 1, "hours_per_epoch": 128} if model in cfg["selection"]["challengers"] else {}
            a = _build(cfg, model, feats, {**params, **fast})
            a.fit(*small, *val)
            size = 4 * (a.get_params().get("n_weights") or len(a.model_.coef_[0]) + 1)       # float32 weights
        if a.lookback:
            a.set_history(_history(df, one, cols, a.lookback))
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            a.predict_proba(x1)
            times.append(1000 * (time.perf_counter() - t0))
        r = runs[name]
        rows.append({"model": model, "size_kb": round(size / 1024, 1), "request_ms": round(float(np.median(times)), 2),
                     "fit_seconds": round(r["cost"]["fit_seconds"], 1), "hours_of_input": a.lookback + 1})
        LOG.info("cost %s", rows[-1])
    torch.set_num_threads(threads)
    out = pd.DataFrame(rows)
    out.to_csv(_out(cfg) / "cost.csv", index=False)
    return out


__all__ = ["apply_rule", "train", "ablate", "tgcn_gates", "outage", "cost", "load_tasks", "tasks", "task_name"]
