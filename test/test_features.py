"""Tests for the district x hour feature builder (Phase 4b): array helpers, leakage, consistency."""
import numpy as np
import pandas as pd
import pytest

from accident_risk.common import load_config
from accident_risk.features import (FeatureInputs, build_feature_frame, check_features, future_any, lag,
                                    past_sum)

TZ = "America/Chicago"


# --------------------------------------------------------------------------- helpers


def test_lag_past_sum_future_any_semantics():
    x = np.arange(1, 7, dtype=float)[:, None]          # 1..6
    assert np.isnan(lag(x, 2)[:2]).all() and lag(x, 2)[2:, 0].tolist() == [1, 2, 3, 4]
    ps = past_sum(x, 2)[:, 0]                           # sum of the 2 previous rows, never row t
    assert np.isnan(ps[:2]).all() and ps[2:].tolist() == [3, 5, 7, 9]
    y = np.array([0, 0, 1, 0, 0, 0], dtype=float)[:, None]
    assert future_any(y, 1)[:, 0].tolist() == [0, 0, 1, 0, 0, 0]
    f3 = future_any(y, 3)[:, 0]                         # rows t..t+2
    assert f3[:4].tolist() == [1, 1, 1, 0] and np.isnan(f3[4:]).all()


def test_past_sum_window_touching_nan_is_nan():
    x = np.array([1, np.nan, 1, 1, 1], dtype=float)[:, None]
    ps = past_sum(x, 2)[:, 0]
    assert np.isnan(ps[2]) and np.isnan(ps[3]) and ps[4] == 2


# --------------------------------------------------------------------------- synthetic city


START = pd.Timestamp("2021-01-01 06:00", tz="UTC")
HOURS = pd.date_range(START - pd.Timedelta(hours=200), periods=24 * 30 + 200, freq="h", tz="UTC")


def _inputs(seed=0, extra_crashes=None, traffic_shift_after=None):
    rng = np.random.default_rng(seed)
    D = [1, 2, 3]
    rows = []
    for d in D:
        for h in HOURS[rng.random(len(HOURS)) < 0.3]:
            rows.append((h, d, int(rng.random() < 0.2)))
    crashes = pd.DataFrame(rows, columns=["hour_utc", "district", "injury_crash"])
    if extra_crashes is not None:
        crashes = pd.concat([crashes, extra_crashes], ignore_index=True)
    adjacency = pd.DataFrame({"district": [1, 2, 2, 3], "neighbour": [2, 1, 3, 2]})
    traffic = pd.DataFrame([(r, h, 20.0 + r + rng.normal(), 0) for r in (10, 20) for h in HOURS],
                           columns=["region_id", "hour_utc", "speed", "was_imputed"])
    if traffic_shift_after is not None:
        traffic.loc[traffic["hour_utc"] > traffic_shift_after, "speed"] += 50
    tw = pd.DataFrame({"region_id": [10, 10, 20], "district": [1, 2, 3], "w_dst": [1.0, 1.0, 1.0]})
    taxi = pd.DataFrame([(a, h, int(rng.integers(0, 20)), 0) for a in range(1, 78) for h in HOURS],
                        columns=["area", "hour_utc", "pickups", "city_feed_gap"])
    aw = pd.DataFrame({"area": [1, 2, 3], "district": [1, 2, 3], "w_src": [1.0, 0.5, 1.0]})
    weather = pd.DataFrame([(d, h, *rng.random(10), 0) for d in D for h in HOURS],
                           columns=["district", "hour_utc", "temperature_2m", "relative_humidity_2m", "precipitation",
                                    "rain", "snowfall", "snow_depth", "wind_speed_10m", "wind_gusts_10m",
                                    "cloud_cover", "weather_code", "was_imputed"])
    roads = pd.DataFrame({"district": [1, 2, 3], "area_km2": [1.0, 2.0, 3.0], "road_km_total": [5.0, 6.0, 7.0]})
    return FeatureInputs(D, crashes, adjacency, roads, traffic, tw, taxi, aw, weather)


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["features"] = {**c["features"], "profile_until": "2021-01-10"}
    return c


def _build(cfg, inp):
    return build_feature_frame(inp, cfg, start=START, end=HOURS[-1])


def test_grid_shape_order_and_checks(cfg):
    df, groups = _build(cfg, _inputs())
    assert len(df) == 3 * (24 * 30)
    meta = {"groups": groups, "targets": [c for c in df if c.startswith("y_")], "labels": ["n_any", "n_injury"]}
    failed = [c for c in check_features(df, meta) if not c.ok]
    assert not failed, [(c.name, c.detail) for c in failed]
    t = df.reset_index(drop=True)
    assert t.loc[0:2, "district"].tolist() == [1, 2, 3] and t.loc[0, "hour_utc"] == START


def test_values_match_definitions(cfg):
    inp = _inputs()
    df, _ = _build(cfg, inp)
    row = df[(df["district"] == 2) & (df["hour_utc"] == START + pd.Timedelta(hours=100))].iloc[0]
    c = inp.crashes
    t = row["hour_utc"]
    cnt = lambda d, a, b: int(((c["district"] == d) & (c["hour_utc"] >= a) & (c["hour_utc"] < b)).sum())
    assert row["crash_lag1"] == cnt(2, t - pd.Timedelta(hours=1), t)
    assert row["crash_24h"] == cnt(2, t - pd.Timedelta(hours=24), t)
    assert row["neighbour_crash_24h"] == cnt(1, t - pd.Timedelta(hours=24), t) + cnt(3, t - pd.Timedelta(hours=24), t)
    assert row["y_any_h3"] == int(cnt(2, t, t + pd.Timedelta(hours=3)) > 0)
    tr = inp.traffic
    assert row["speed_lag1"] == pytest.approx(
        tr[(tr.region_id == 10) & (tr.hour_utc == t - pd.Timedelta(hours=1))]["speed"].iloc[0], rel=1e-5)
    tx = inp.taxi
    assert row["taxi_pickups_lag1"] == pytest.approx(
        0.5 * tx[(tx.area == 2) & (tx.hour_utc == t - pd.Timedelta(hours=1))]["pickups"].iloc[0], rel=1e-5)


def test_no_leakage_from_the_future(cfg):
    """Changing anything after time T must not change any feature of a row at or before T."""
    T = START + pd.Timedelta(days=20)
    base, groups = _build(cfg, _inputs())
    extra = pd.DataFrame({"hour_utc": [T + pd.Timedelta(hours=k) for k in range(0, 48)] * 3,
                          "district": [1] * 48 + [2] * 48 + [3] * 48, "injury_crash": 1})
    future, _ = _build(cfg, _inputs(extra_crashes=extra, traffic_shift_after=T - pd.Timedelta(hours=1)))
    feats = [f for g in groups.values() for f in g]
    past = base["hour_utc"] <= T
    pd.testing.assert_frame_equal(base.loc[past, feats].reset_index(drop=True),
                                  future.loc[past, feats].reset_index(drop=True))
    # ... while the targets of rows just before T do see the future crashes
    before = (base["hour_utc"] == T - pd.Timedelta(hours=2))
    assert (future.loc[before, "y_any_h3"] == 1).all()


def test_profiles_ignore_data_after_profile_until(cfg):
    T = pd.Timestamp(cfg["features"]["profile_until"]).tz_localize(TZ) + pd.Timedelta(days=1)
    base, _ = _build(cfg, _inputs())
    shifted, _ = _build(cfg, _inputs(traffic_shift_after=T.tz_convert("UTC")))
    np.testing.assert_allclose(base["speed_typical"], shifted["speed_typical"])


# --------------------------------------------------------------------------- real feature table


@pytest.mark.data
def test_real_feature_table_passes_checks():
    from accident_risk.features import load_features
    c = load_config()
    if not (c.paths.features / "feature_meta.json").exists():
        pytest.skip("feature table not built (run: accident-risk features)")
    df, meta = load_features(c)
    failed = [(x.name, x.detail) for x in check_features(df, meta) if not x.ok]
    assert not failed, failed
