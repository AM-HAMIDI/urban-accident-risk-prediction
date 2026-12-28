"""Small documented search for the deep models, scored by PR-AUC on the validation year.

Every setting trains on the training period and stops early on the validation year, exactly like a harness
run; the test year is not even loaded into the search. All results go to
``reports/harness/search/<model>.csv``, one row per setting. The winner is written by hand into
``config.yaml: harness.model_params``."""
from __future__ import annotations

import json
import time

import pandas as pd

from ..common import LOG, Config, utcnow
from ..harness.runner import _build, _history, _xy, feature_list, load_harness_frame
from ..harness.split import main_split
from ..features import META


def search(cfg: Config, model: str, settings: list[dict], target: str = "any", horizon: int = 1) -> pd.DataFrame:
    ycol = f"y_{target}_h{horizon}"
    df, meta = load_harness_frame(cfg, [ycol])
    feats = feature_list(meta)
    cols = list(dict.fromkeys(META + meta["groups"]["calendar"] + feats))
    masks = main_split(cfg).masks(df["hour_utc"], horizon, cfg["city"]["timezone"])
    keep = df["hour_utc"] <= df.loc[masks["val"], "hour_utc"].max()              # drop the test year
    df, masks = df[keep], {k: m[keep.to_numpy()] for k, m in masks.items() if k != "test"}
    train, val = (_xy(df, masks[k], cols, ycol) for k in ("train", "val"))
    out = cfg.paths.harness / "search"
    out.mkdir(parents=True, exist_ok=True)
    base, rows = (cfg["harness"].get("model_params") or {}).get(model, {}), []
    for s in settings:
        a = _build(cfg, model, feats, {**base, **s})
        a.set_history(_history(df, masks["val"], cols, a.lookback))
        t0 = time.perf_counter()
        a.fit(*train, *val)
        log = [r["stop_pr_auc"] for r in a.log_]
        rows.append({"model": model, "target": target, "horizon_h": horizon, "setting": json.dumps(s, sort_keys=True),
                     "val_pr_auc": max(log), "best_epoch": log.index(max(log)) + 1, "epochs_run": len(log),
                     "fit_seconds": round(time.perf_counter() - t0, 1),
                     "params": json.dumps(a.get_params(), sort_keys=True), "finished": f"{utcnow():%Y-%m-%dT%H:%M:%SZ}"})
        LOG.info("search %s %s: val PR-AUC %.4f", model, s, max(log))
        f = out / f"{model}.csv"                                                 # append, so that runs can be split
        pd.DataFrame(rows[-1:]).to_csv(f, mode="a", header=not f.exists(), index=False)
    return pd.DataFrame(rows)
