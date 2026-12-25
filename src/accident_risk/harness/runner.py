"""Run one model through the harness: features -> split -> fit -> predict -> evaluate -> log.

Every model, from the trivial reference rates to T-GCN, goes through exactly this function, so
all results are comparable: same rows, same split and purge, same threshold rule, same frozen
risk levels, same metrics.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..common import LOG, Config
from ..features import META, load_features
from .adapters import make_adapter
from .evaluate import binary_metrics, evaluate
from .split import main_split, rolling_folds
from .tracking import RunLogger


def feature_list(meta: dict, groups: list[str] | None = None, drop_groups: list[str] | None = None) -> list[str]:
    g = meta["groups"]
    use = [k for k in (groups or g) if k in g and k not in (drop_groups or [])]
    return [f for k in use for f in g[k]]


def load_harness_frame(cfg: Config, targets: list[str] | None = None):
    """The feature table with meta, all features and the requested target columns."""
    from ..common import read_json
    meta = read_json(cfg.paths.features / "feature_meta.json")
    if meta is None:
        raise FileNotFoundError("no feature table yet: run `accident-risk features`")
    cols = META + feature_list(meta) + (targets or meta["targets"])
    return load_features(cfg, columns=list(dict.fromkeys(cols)))


def _xy(df: pd.DataFrame, mask: np.ndarray, cols: list[str], ycol: str):
    m = mask & df[ycol].notna().to_numpy()
    return df.loc[m, cols].reset_index(drop=True), df.loc[m, ycol].to_numpy(dtype="int8")


def _history(df: pd.DataFrame, mask: np.ndarray, cols: list[str], lookback: int) -> pd.DataFrame:
    """Feature rows of the ``lookback`` hours just before a period. Features of hour t only use data up
    to t, so this is what a live system would have at that moment; labels are not included."""
    start = df["hour_utc"].iloc[int(np.argmax(mask))]
    sel = (df["hour_utc"] >= start - pd.Timedelta(hours=lookback)) & (df["hour_utc"] < start)
    return df.loc[sel, cols].reset_index(drop=True)


def load_graph(cfg: Config) -> tuple[list[int], np.ndarray]:
    """Districts and their symmetric 0/1 shared-border adjacency."""
    a = pd.read_parquet(cfg.paths.clean / "district_adjacency.parquet")
    d = sorted(set(a["district"]) | set(a["neighbour"]))
    m = pd.crosstab(a["district"], a["neighbour"]).reindex(index=d, columns=d, fill_value=0).to_numpy()
    return d, ((m + m.T) > 0).astype("float32")


def _build(cfg: Config, model: str, feats: list[str], params: dict):
    adapter = make_adapter(model, feats, **params)
    if adapter.needs_graph:
        adapter.set_graph(*load_graph(cfg))
    return adapter


def run_experiment(cfg: Config, model: str, target: str = "any", horizon: int = 1, params: dict | None = None,
                   folds: bool = False, df: pd.DataFrame | None = None, meta: dict | None = None,
                   groups: list[str] | None = None, drop_groups: list[str] | None = None,
                   use_mlflow: bool | None = None, tag: str = "") -> dict:
    """Fit on train, choose threshold / risk cuts on validation, report on test (and folds)."""
    params = {**(cfg["harness"].get("model_params") or {}).get(model, {}), **(params or {})}
    tz = cfg["city"]["timezone"]
    ycol = f"y_{target}_h{horizon}"
    if df is None or meta is None:
        df, meta = load_harness_frame(cfg, [ycol])
    if ycol not in df:
        raise KeyError(f"target {ycol} not in the feature table; available: {meta['targets']}")
    feats = feature_list(meta, groups, drop_groups)
    cols = list(dict.fromkeys(META + meta["groups"].get("calendar", []) + feats))
    split = main_split(cfg)
    masks = split.masks(df["hour_utc"], horizon, tz)
    Xtr, ytr = _xy(df, masks["train"], cols, ycol)
    Xva, yva = _xy(df, masks["val"], cols, ycol)
    Xte, yte = _xy(df, masks["test"], cols, ycol)
    run_params = {"model": model, "target": target, "horizon_h": horizon, "target_column": ycol,
                  "split": split.periods, "feature_version": meta.get("version"),
                  "feature_groups": groups or list(meta["groups"]), "dropped_groups": drop_groups or [],
                  "n_features": len(feats), "rows_train": len(ytr), "rows_val": len(yva), "rows_test": len(yte),
                  **{f"param_{k}": v for k, v in params.items()}}
    name = f"{model}_{target}_h{horizon}" + (f"_{tag}" if tag else "")
    log = RunLogger(cfg, name, run_params, tags={"model": model, "target": target, "horizon": str(horizon)},
                    use_mlflow=use_mlflow)
    LOG.info("harness: %s  train %d / val %d / test %d rows, %d features", name, len(ytr), len(yva), len(yte),
             len(feats))

    adapter = _build(cfg, model, feats, params)
    k = adapter.lookback
    if k:
        adapter.set_history(_history(df, masks["val"], cols, k))
    t0 = time.perf_counter()
    adapter.fit(Xtr, ytr, Xva, yva)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_val = adapter.predict_proba(Xva)
    if k:
        adapter.set_history(_history(df, masks["test"], cols, k))
    p_test = adapter.predict_proba(Xte)
    pred_s = time.perf_counter() - t0

    ev = evaluate(yva, p_val, yte, p_test, Xte, cfg["harness"]["risk_levels"])
    cost = {"fit_seconds": fit_s, "predict_ms_per_1000_rows": 1000 * pred_s / max(len(yva) + len(yte), 1) * 1000}
    log.log_metrics(ev["val"], "val_")
    log.log_metrics(ev["test"], "test_")
    log.log_metrics(cost, "cost_")
    log.log_metrics(ev["risk_cuts"], "risk_cut_")
    crit = ev["levels_test"].set_index("level").loc["Critical"]
    log.log_metrics({"critical_lift": crit["lift"], "critical_share_of_crashes": crit["share_of_crashes"]}, "test_")
    log.log_table("levels_val", ev["levels_val"])
    log.log_table("levels_test", ev["levels_test"])
    log.log_table("breakdown_test", ev["breakdown_test"])
    log.log_table("calibration_test", ev["calibration_test"])
    pd.DataFrame({"district": Xte["district"], "hour_utc": Xte["hour_utc"], "y": yte,
                  "p": np.asarray(p_test, dtype="float32")}).to_parquet(log.dir / "predictions_test.parquet",
                                                                          index=False)
    for tname, table in adapter.tables(Xva).items():
        log.log_table(tname, table)
    log.log_json("pr_curve_test", ev["pr_curve_test"])
    log.log_json("adapter_params", adapter.get_params())

    fold_rows = []
    if folds:
        for f in rolling_folds(cfg):
            fm = f.masks(df["hour_utc"], horizon, tz)
            Xa, ya = _xy(df, fm["train"], cols, ycol)
            Xb, yb = _xy(df, fm["val"], cols, ycol)
            fa = _build(cfg, model, feats, params).fit(Xa, ya)
            if k:
                fa.set_history(_history(df, fm["val"], cols, k))
            pb = fa.predict_proba(Xb)
            m = binary_metrics(yb, pb)
            fold_rows.append({"fold": f.name, "val_period": f"{f.periods['val'][0]}..{f.periods['val'][1]}",
                              "rows_train": len(ya), **{k: m[k] for k in ("n", "base_rate", "pr_auc", "roc_auc",
                                                                            "brier")}})
        ft = pd.DataFrame(fold_rows)
        log.log_table("folds", ft)
        log.log_metrics({"pr_auc_mean": ft["pr_auc"].mean(), "pr_auc_std": ft["pr_auc"].std(ddof=0),
                         "roc_auc_mean": ft["roc_auc"].mean()}, "folds_")

    summary = log.finish({"name": name, "threshold": ev["threshold"], "risk_cuts": ev["risk_cuts"],
                          "val": ev["val"], "test": ev["test"], "cost": cost, "folds": fold_rows,
                          "levels_test": ev["levels_test"].to_dict(orient="records")})
    LOG.info("harness: %s  test PR-AUC %.4f (base rate %.4f)  ROC-AUC %.4f  F1 %.4f", name,
             ev["test"]["pr_auc"], ev["test"]["base_rate"], ev["test"]["roc_auc"], ev["test"]["f1"])
    return summary
