"""Chronological split: disjoint, ordered, purged by the horizon, DST-safe."""
import pandas as pd
import pytest

from accident_risk.common import load_config
from accident_risk.harness.split import Split, main_split, rolling_folds

TZ = "America/Chicago"
HOURS = pd.Series(pd.date_range("2023-12-25", "2025-01-10", freq="h", tz="UTC"))
S = Split("t", {"train": ("2023-12-25", "2023-12-31"), "val": ("2024-01-01", "2024-12-31"),
                "test": ("2025-01-01", "2025-01-05")})


@pytest.mark.parametrize("h", [1, 3, 24])
def test_periods_disjoint_and_target_window_inside(h):
    m = S.masks(HOURS, h, TZ)
    assert not (m["train"] & m["val"]).any() and not (m["val"] & m["test"]).any()
    b = S.bounds(TZ)
    for p, mask in m.items():
        t = HOURS[mask]
        assert t.min() >= b[p][0] and (t + pd.Timedelta(hours=h)).max() <= b[p][1]
    gap = HOURS[m["val"]].min() - HOURS[m["train"]].max()
    assert gap == pd.Timedelta(hours=h)


def test_periods_use_local_midnight():
    m = S.masks(HOURS, 1, TZ)
    first_val = HOURS[m["val"]].min()
    assert first_val == pd.Timestamp("2024-01-01 06:00", tz="UTC")  # 00:00 CST
    assert HOURS[m["val"]].max() == pd.Timestamp("2025-01-01 05:00", tz="UTC")


def test_overlapping_periods_rejected():
    bad = Split("bad", {"train": ("2023-01-01", "2024-01-05"), "val": ("2024-01-01", "2024-12-31")})
    with pytest.raises(ValueError):
        bad.masks(HOURS, 1, TZ)


def test_configured_splits_are_valid():
    cfg = load_config()
    for s in [main_split(cfg), *rolling_folds(cfg)]:
        s.validate(cfg["city"]["timezone"])
    assert len(rolling_folds(cfg)) == 3
    assert main_split(cfg).periods["test"] == ("2025-01-01", "2025-12-31")
