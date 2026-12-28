"""Optuna search for the XGBoost parameters. Each trial trains on the main training period and is scored
by PR-AUC on the validation year; the test year is never touched. The winner is written by hand into
``config.yaml: harness.model_params.xgboost`` so that a run never depends on a hidden file."""
from __future__ import annotations

import optuna
import xgboost as xgb

from ...common import LOG, Config
from ...harness.runner import _xy, feature_list, load_harness_frame
from ...harness.split import main_split


def tune(cfg: Config, target: str = "any", horizon: int = 1, trials: int = 20, train_from: str = "2021-01-01") -> dict:
    """Trials use the most recent training years only (``train_from``) to stay fast."""
    ycol = f"y_{target}_h{horizon}"
    df, meta = load_harness_frame(cfg, [ycol])
    feats = feature_list(meta)
    masks = main_split(cfg).masks(df["hour_utc"], horizon, cfg["city"]["timezone"])
    recent = (df["hour_utc"] >= train_from).to_numpy()
    Xtr, ytr = _xy(df, masks["train"] & recent, feats, ycol)
    Xva, yva = _xy(df, masks["val"], feats, ycol)
    del df
    dtr = xgb.QuantileDMatrix(Xtr, ytr)
    dva = xgb.QuantileDMatrix(Xva, yva, ref=dtr)
    w = float((ytr == 0).sum() / (ytr == 1).sum())

    def objective(trial: optuna.Trial) -> float:
        p = {"max_depth": trial.suggest_int("max_depth", 3, 9),
             "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
             "min_child_weight": trial.suggest_float("min_child_weight", 1, 300, log=True),
             "subsample": trial.suggest_float("subsample", 0.5, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
             "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50, log=True)}
        b = xgb.train({**p, "objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist",
                       "scale_pos_weight": w, "seed": 0}, dtr, 600, evals=[(dva, "val")],
                      early_stopping_rounds=30, verbose_eval=False)
        LOG.info("trial %d: val PR-AUC %.4f (%d trees) %s", trial.number, b.best_score, b.best_iteration + 1, p)
        return b.best_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=trials)
    return {"val_pr_auc": study.best_value, "params": study.best_params}
