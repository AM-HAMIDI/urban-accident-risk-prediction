"""Paired weekly block bootstrap and the calibration table."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from accident_risk.harness.evaluate import calibration_table
from accident_risk.harness.significance import paired_bootstrap


@pytest.fixture(scope="module")
def runs():
    """20 weeks x 3 districts; ``good`` knows the risk, ``noisy`` sees it through noise."""
    rng = np.random.default_rng(0)
    hours = pd.date_range("2025-01-01", periods=20 * 168, freq="h", tz="UTC")
    base = pd.DataFrame({"district": np.tile([1, 2, 3], len(hours)), "hour_utc": np.repeat(hours, 3)})
    risk = rng.uniform(0.05, 0.7, len(base))
    base["y"] = (rng.random(len(base)) < risk).astype(int)
    return base.assign(p=risk), base.assign(p=np.clip(risk + rng.normal(0, 0.4, len(base)), 0, 1))


def test_clear_difference_is_outside_the_interval(runs):
    good, noisy = runs
    r = paired_bootstrap(good, noisy, reps=50)
    assert r["weeks"] == 20
    assert r["pr_auc_a"] == pytest.approx(average_precision_score(good["y"], good["p"]))
    assert r["difference"] == pytest.approx(r["pr_auc_a"] - r["pr_auc_b"])
    assert 0 < r["ci_low"] < r["difference"] < r["ci_high"]


def test_direction_flips_with_the_order_and_seed_fixes_the_draws(runs):
    a, b = (paired_bootstrap(*x, reps=20) for x in (runs, runs[::-1]))
    assert a["difference"] == pytest.approx(-b["difference"])
    assert a["ci_low"] == pytest.approx(-b["ci_high"])
    assert paired_bootstrap(*runs, reps=20) == a


def test_same_model_has_no_difference(runs):
    r = paired_bootstrap(runs[0], runs[0], reps=10)
    assert r["difference"] == r["ci_low"] == r["ci_high"] == 0


def test_equal_skill_is_rarely_called_different(runs):
    """Two models with independent noise of the same size. A 95 % interval misses zero now and then, so one
    pair proves nothing: count the misses over 15 pairs. A broken interval misses most of the time."""
    good, missed = runs[0], 0
    for seed in range(15):
        rng = np.random.default_rng(seed)
        a, b = (good.assign(p=np.clip(good["p"] + rng.normal(0, 0.3, len(good)), 0, 1)) for _ in range(2))
        r = paired_bootstrap(a, b, reps=60)
        missed += not r["ci_low"] < 0 < r["ci_high"]
    assert missed <= 4


def test_weeks_are_drawn_whole(runs):
    """Everything interesting happens in one week, so the interval is wide; drawing rows would hide that."""
    good, _ = runs
    week = (good["hour_utc"] - good["hour_utc"].min()) // pd.Timedelta(days=7)
    one = good.assign(p=np.where(week == 3, good["p"], 0.3))
    flat = good.assign(p=0.3)
    r = paired_bootstrap(one, flat, reps=200)
    assert r["ci_low"] == pytest.approx(0, abs=1e-12)                    # week 3 is missing in 36 % of the draws
    assert r["ci_high"] > 1.5 * r["difference"]


def test_row_order_is_irrelevant_and_different_rows_are_rejected(runs):
    good, noisy = runs
    assert paired_bootstrap(good, noisy.sample(frac=1, random_state=0), reps=10) == paired_bootstrap(good, noisy, 10)
    with pytest.raises(ValueError, match="same rows"):
        paired_bootstrap(good, noisy.iloc[3:], reps=5)
    with pytest.raises(ValueError, match="same rows"):
        paired_bootstrap(good, noisy.assign(y=1 - noisy["y"]), reps=5)


def test_calibration_table_of_a_calibrated_and_an_overconfident_model(runs):
    good = runs[0]
    t = calibration_table(good["y"], good["p"])
    assert len(t) == 10 and t["n"].sum() == len(good) and t["n"].max() - t["n"].min() <= 1
    assert t["mean_predicted"].is_monotonic_increasing
    assert (t["mean_predicted"] - t["observed_rate"]).abs().max() < 0.07
    double = calibration_table(good["y"], np.clip(2 * good["p"], 0, 1))
    assert (double["mean_predicted"] - double["observed_rate"]).max() > 0.2


def test_calibration_table_with_ties():
    y = np.array([0, 1, 1, 0, 1, 1])
    t = calibration_table(y, np.full(6, 0.4))                            # constant model: one bin
    assert t.to_dict("list") == {"n": [6], "mean_predicted": [pytest.approx(0.4)], "observed_rate": [4 / 6]}
    t = calibration_table(y, np.array([0.1, 0.9, 0.9, 0.1, 0.9, 0.9]))    # equal predictions share a bin
    assert t["n"].tolist() == [2, 4] and t["observed_rate"].tolist() == [0, 1]
