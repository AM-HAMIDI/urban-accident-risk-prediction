"""The single evaluator used for every model.

* Ranking / calibration: PR-AUC (average precision, primary metric), ROC-AUC, Brier score, log loss.
* Decision metrics: Precision, Recall, F1 at one threshold, chosen on the **validation** period
  (maximum F1) and applied unchanged to the test period.
* Risk levels: Low / Medium / High / Critical cut at fixed shares of the validation predictions
  (``harness.risk_levels``), frozen and applied to the test period. Reported as a level x outcome
  table with the observed crash rate and lift per level.
* Error analysis: the same metrics per district, local hour, weekday / weekend and wet / dry.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
                             roc_auc_score)

LEVELS = ["Low", "Medium", "High", "Critical"]


def _both_classes(y) -> bool:
    return 0 < np.sum(y) < len(y)


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float | None = None) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    m = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()) if len(y) else float("nan")}
    if _both_classes(y):
        m.update(pr_auc=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
                 log_loss=float(log_loss(y, p)))
    else:
        m.update(pr_auc=float("nan"), roc_auc=float("nan"), log_loss=float("nan"))
    m["brier"] = float(brier_score_loss(y, p)) if len(y) else float("nan")
    m["pr_auc_lift"] = m["pr_auc"] / m["base_rate"] if m["base_rate"] else float("nan")
    if threshold is not None:
        pred = p >= threshold
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        m.update(threshold=float(threshold), precision=prec, recall=rec,
                 f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0, alert_rate=float(pred.mean()))
    return m


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 (on validation predictions)."""
    prec, rec, thr = precision_recall_curve(np.asarray(y, dtype=int), np.asarray(p, dtype=float))
    f1 = np.where(prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12), 0)
    return float(thr[int(np.argmax(f1))])


def risk_cuts(p_val: np.ndarray, shares: dict[str, float]) -> list[float]:
    """Ascending cut points [Low|Medium, Medium|High, High|Critical] so that, on validation, the top
    ``shares['Critical']`` of predictions are Critical, the next ``shares['High']`` High, etc."""
    c, h, m = shares["Critical"], shares["High"], shares["Medium"]
    qs = [1 - c - h - m, 1 - c - h, 1 - c]
    return [float(np.quantile(p_val, q)) for q in qs]


def assign_levels(p: np.ndarray, cuts: list[float]) -> np.ndarray:
    """0 = Low ... 3 = Critical (p > cut k -> at least level k+1). Ties stay in the lower level, so a
    model with constant predictions puts every row in Low instead of Critical."""
    return np.searchsorted(np.asarray(cuts), np.asarray(p, dtype=float), side="left").astype("int8")


def level_table(y: np.ndarray, levels: np.ndarray) -> pd.DataFrame:
    """Level x outcome table: rows, crashes, observed rate, lift over the base rate, share of all
    positives captured."""
    y = np.asarray(y, dtype=int)
    base = y.mean() if len(y) else np.nan
    rows = []
    for i, name in enumerate(LEVELS):
        sel = levels == i
        n, pos = int(sel.sum()), int(y[sel].sum())
        rows.append({"level": name, "rows": n, "share_rows": n / len(y) if len(y) else np.nan,
                     "no_crash": n - pos, "crash": pos, "crash_rate": pos / n if n else np.nan,
                     "lift": (pos / n) / base if n and base else np.nan,
                     "share_of_crashes": pos / y.sum() if y.sum() else np.nan})
    return pd.DataFrame(rows)


def breakdown(frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float,
              by: dict[str, pd.Series]) -> pd.DataFrame:
    """Metrics per group for error analysis; ``by`` maps a dimension name to a group label per row."""
    out = []
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    for dim, labels in by.items():
        labels = np.asarray(labels)
        for g in pd.unique(labels):
            sel = labels == g
            m = binary_metrics(y[sel], p[sel], threshold)
            out.append({"dimension": dim, "group": g, **{k: m[k] for k in
                        ("n", "base_rate", "pr_auc", "roc_auc", "precision", "recall", "f1", "brier")}})
    return pd.DataFrame(out).sort_values(["dimension", "group"]).reset_index(drop=True)


def default_breakdowns(X: pd.DataFrame) -> dict[str, pd.Series]:
    by = {"district": X["district"].astype(int)}
    if "hour" in X:
        by["hour"] = X["hour"].astype(int)
    if "is_weekend" in X:
        by["day_type"] = np.where(X["is_weekend"].astype(bool), "weekend", "weekday")
    if "w_is_wet" in X:
        by["weather"] = np.where(X["w_is_wet"].astype(bool), "wet", "dry")
    return by


def pr_curve_points(y: np.ndarray, p: np.ndarray, n: int = 200) -> dict:
    """Operating points of the PR curve in increasing recall, without sklearn's synthetic
    (recall 0, precision 1) end point; plot as a step function (as average precision integrates)."""
    prec, rec, _ = precision_recall_curve(np.asarray(y, dtype=int), np.asarray(p, dtype=float))
    prec, rec = prec[:-1][::-1], rec[:-1][::-1]
    idx = np.unique(np.linspace(0, len(prec) - 1, min(n, len(prec))).astype(int))
    return {"precision": prec[idx].round(5).tolist(), "recall": rec[idx].round(5).tolist()}


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Reliability curve: mean prediction against observed rate in equally filled bins."""
    d = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    b = pd.qcut(d["p"].rank(method="dense"), bins, labels=False, duplicates="drop") if d["p"].nunique() > 1 else 0
    return d.groupby(b if not np.isscalar(b) else np.zeros(len(d), dtype=int)).agg(
        n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).reset_index(drop=True)


def evaluate(y_val, p_val, y_test, p_test, X_test: pd.DataFrame, risk_shares: dict) -> dict:
    """Full evaluation of one model: threshold and risk cuts frozen on validation, applied to test."""
    thr = best_f1_threshold(y_val, p_val)
    cuts = risk_cuts(p_val, risk_shares)
    lv_val, lv_test = assign_levels(p_val, cuts), assign_levels(p_test, cuts)
    return {
        "threshold": thr,
        "risk_cuts": dict(zip(["Medium", "High", "Critical"], cuts)),
        "val": binary_metrics(y_val, p_val, thr),
        "test": binary_metrics(y_test, p_test, thr),
        "levels_val": level_table(y_val, lv_val),
        "levels_test": level_table(y_test, lv_test),
        "breakdown_test": breakdown(X_test, y_test, p_test, thr, default_breakdowns(X_test)),
        "calibration_test": calibration_table(y_test, p_test),
        "pr_curve_test": pr_curve_points(y_test, p_test),
    }
