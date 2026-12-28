"""The single evaluator: metric values, threshold choice, frozen risk levels, breakdowns."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from accident_risk.harness.evaluate import (LEVELS, assign_levels, best_f1_threshold, binary_metrics, breakdown,
                                            evaluate, level_table, risk_cuts)

SHARES = {"Critical": 0.10, "High": 0.20, "Medium": 0.30}


def _data(n=5000, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    y = (rng.random(n) < p * 0.5).astype(int)
    return y, p


def test_binary_metrics_match_definitions():
    y = np.array([1, 0, 1, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.4])
    m = binary_metrics(y, p, threshold=0.5)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    # predicted positive: 0.9 (tp), 0.8 (fp), 0.7 (tp) -> P = 2/3, R = 2/3
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3) and m["alert_rate"] == pytest.approx(0.5)


def test_single_class_gives_nan_ranking_metrics():
    m = binary_metrics(np.zeros(4), np.full(4, 0.2), 0.5)
    assert np.isnan(m["pr_auc"]) and np.isnan(m["roc_auc"]) and m["recall"] == 0.0


def test_best_f1_threshold_is_optimal():
    y, p = _data()
    t = best_f1_threshold(y, p)
    f1 = binary_metrics(y, p, t)["f1"]
    for other in np.linspace(0.05, 0.95, 19):
        assert binary_metrics(y, p, other)["f1"] <= f1 + 1e-9


def test_risk_levels_have_configured_shares_on_validation():
    _, p = _data(20000)
    cuts = risk_cuts(p, SHARES)
    lv = assign_levels(p, cuts)
    shares = np.bincount(lv, minlength=4) / len(p)
    assert shares == pytest.approx([0.4, 0.3, 0.2, 0.1], abs=0.01)
    assert assign_levels(np.array([0.0, 1.0]), cuts).tolist() == [0, 3]


def test_constant_predictions_are_all_low():
    p = np.full(100, 0.3)
    assert (assign_levels(p, risk_cuts(p, SHARES)) == 0).all()


def test_level_table_counts_and_lift():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    lv = np.array([0, 0, 3, 3, 2, 1, 1, 2])
    t = level_table(y, lv).set_index("level")
    assert list(t.index) == LEVELS
    assert t.loc["Critical", "crash"] == 2 and t.loc["Critical", "crash_rate"] == 1.0
    assert t.loc["Critical", "lift"] == pytest.approx(1 / (3 / 8))
    assert t["rows"].sum() == 8 and t["share_of_crashes"].sum() == pytest.approx(1)


def test_breakdown_groups():
    y, p = _data(1000)
    labels = pd.Series(np.where(np.arange(1000) < 600, "a", "b"))
    b = breakdown(pd.DataFrame(), y, p, 0.3, {"grp": labels})
    assert b["n"].tolist() == [600, 400]
    assert b.loc[0, "pr_auc"] == pytest.approx(average_precision_score(y[:600], p[:600]))


def test_evaluate_freezes_threshold_and_cuts_on_validation():
    yv, pv = _data(4000, 1)
    yt, pt = _data(4000, 2)
    Xt = pd.DataFrame({"district": np.repeat([1, 2], 2000), "hour": np.tile(np.arange(24), 167)[:4000],
                       "is_weekend": 0, "w_is_wet": 0})
    r = evaluate(yv, pv, yt, pt * 0.5, Xt, SHARES)  # test predictions shifted down
    assert r["test"]["threshold"] == r["val"]["threshold"] == r["threshold"]
    assert r["levels_val"]["share_rows"].tolist() == pytest.approx([0.4, 0.3, 0.2, 0.1], abs=0.01)
    # frozen cuts: with lower test predictions, fewer test rows reach Critical
    assert r["levels_test"].set_index("level").loc["Critical", "share_rows"] < 0.05
    assert set(r["breakdown_test"]["dimension"]) == {"district", "hour", "day_type", "weather"}


def test_pr_curve_points_increasing_recall_without_synthetic_point():
    from accident_risk.harness.evaluate import pr_curve_points
    pts = pr_curve_points(np.array([1, 0, 1, 0]), np.full(4, 0.5))   # constant model: one operating point
    assert pts == {"precision": [0.5], "recall": [1.0]}
    y, p = _data(2000)
    r = pr_curve_points(y, p)["recall"]
    assert r == sorted(r)
