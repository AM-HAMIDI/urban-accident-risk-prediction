"""Is the PR-AUC gap between two models larger than the noise of one test year?

Paired block bootstrap: whole weeks of the test period are drawn with replacement, and both models are
scored on the same drawn weeks. Weeks keep the dependence between neighbouring hours and districts,
which drawing single rows would ignore. With few weeks the interval is a little too narrow: on simulated pairs
of equally good models (20 weeks, 60 draws) it missed zero in 9 of 80 cases instead of the nominal 4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..common import Config


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, reps: int = 200, seed: int = 0) -> dict:
    """``a`` and ``b`` have columns district, hour_utc, y, p on the same rows. Difference = a - b."""
    key = ["hour_utc", "district"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b) or (m["y_a"] != m["y_b"]).any():
        raise ValueError("the two runs were not scored on the same rows")
    week = ((m["hour_utc"] - m["hour_utc"].min()) // pd.Timedelta(days=7)).to_numpy()
    y, pa, pb = m["y_a"].to_numpy(), m["p_a"].to_numpy(), m["p_b"].to_numpy()
    n_weeks = week.max() + 1
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, n_weeks, n_weeks), minlength=n_weeks)[week]   # weight = times drawn
        diffs.append(average_precision_score(y, pa, sample_weight=w) - average_precision_score(y, pb, sample_weight=w))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"pr_auc_a": float(average_precision_score(y, pa)), "pr_auc_b": float(average_precision_score(y, pb)),
            "difference": float(average_precision_score(y, pa) - average_precision_score(y, pb)),
            "ci_low": float(lo), "ci_high": float(hi), "weeks": int(n_weeks), "reps": reps}


def compare(cfg: Config, reference: str, reps: int = 200) -> pd.DataFrame:
    """Every model against ``reference``, per target and horizon, from the latest runs. Written to
    ``reports/harness/significance.csv``, which ``harness report`` shows."""
    from .report import latest_runs
    preds = {}
    for s in latest_runs(cfg):
        f = s["_dir"] / "predictions_test.parquet"
        if f.exists():
            preds.setdefault((s["params"]["target"], s["params"]["horizon_h"]), {})[s["name"]] = (s, f)
    rows = []
    for (target, h), runs in sorted(preds.items()):
        ref = runs.get(f"{reference}_{target}_h{h}")
        if ref is None:
            continue
        b = pd.read_parquet(ref[1])
        for name, (s, f) in sorted(runs.items()):
            if s is not ref[0]:
                rows.append({"target": target, "horizon_h": h, "model": s["params"]["model"], "run": name,
                             "reference": reference, "run_id": s["run_id"], "reference_run_id": ref[0]["run_id"],
                             **paired_bootstrap(pd.read_parquet(f), b, reps)})
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(cfg.paths.harness / "significance.csv", index=False)
    return t
