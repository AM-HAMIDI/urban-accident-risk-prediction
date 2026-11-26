"""Unit tests for the cleaning rules on small synthetic inputs (no network, no real data)."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from accident_risk import clean as C
from accident_risk.common import load_config
from accident_risk.validate import run_checks

TZ = "America/Chicago"


# --------------------------------------------------------------------------- helpers


def test_localize_handles_dst_ambiguous_and_nonexistent():
    ts = pd.Series(pd.to_datetime(["2023-11-05 01:30", "2023-03-12 02:30", "2023-06-01 12:00"]))
    out = C.localize(ts, TZ)
    assert out.notna().all()
    assert out.iloc[0].utcoffset() == pd.Timedelta(hours=-5)   # first occurrence = CDT
    assert out.iloc[1] == pd.Timestamp("2023-03-12 03:00", tz=TZ)  # shifted out of the gap
    assert out.iloc[2].tz_convert("UTC").hour == 17


def test_gap_lengths():
    assert C.gap_lengths(pd.Series([False, True, True, False, True])).tolist() == [2, 1]
    assert C.gap_lengths(pd.Series([False, False])).tolist() == []


def test_same_slot_median_fill_uses_same_hour_and_weekday():
    hours = pd.date_range("2024-01-01", periods=24 * 21, freq="h", tz="UTC")
    df = pd.DataFrame({"region_id": 1, "hour_utc": hours, "speed": hours.hour.astype(float)})
    df.loc[300, "speed"] = np.nan
    out = C.same_slot_median_fill(df.copy(), "region_id", ["speed"], TZ)
    assert out.loc[300, "speed"] == df.loc[300, "hour_utc"].hour


def test_hierarchical_fill_falls_back_when_slot_never_observed():
    hours = pd.date_range("2024-01-01", periods=24 * 21, freq="h", tz="UTC")
    df = pd.DataFrame({"region_id": 1, "hour_utc": hours, "speed": 20.0})
    local = hours.tz_convert(TZ)
    df.loc[(local.hour == 3) & (local.day_of_week == 0), "speed"] = np.nan   # slot never observed
    df.loc[local.hour == 4, "speed"] = np.nan                               # hour never observed
    out, stages = C.hierarchical_median_fill(df.copy(), "region_id", "speed", TZ)
    assert out["speed"].notna().all() and (out["speed"] == 20.0).all()
    assert stages["same hour + weekday"] == 0
    assert stages["same hour, any weekday"] == 3 and stages["region median"] == 21


def test_speed_parsing():
    assert C._speed_mph("30 mph") == 30
    assert C._speed_mph("50") == pytest.approx(31.1, abs=0.1)
    assert C._speed_mph(["25 mph", "30 mph"]) == 25
    assert np.isnan(C._speed_mph(None))


# --------------------------------------------------------------------------- crashes end to end

HEADER = C.CRASH_REFERENCE


def _row(**kw):
    base = {c: "" for c in HEADER}
    base.update({
        "crash_record_id": "a", "crash_date": "06/01/2023 05:30:00 PM", "posted_speed_limit": "30",
        "weather_condition": "CLEAR", "lighting_condition": "DAYLIGHT", "roadway_surface_cond": "DRY",
        "beat_of_occurrence": "111", "num_units": "2", "most_severe_injury": "NO INDICATION OF INJURY",
        "injuries_total": "0", "injuries_fatal": "0", "injuries_incapacitating": "0",
        "injuries_non_incapacitating": "0", "injuries_reported_not_evident": "0", "injuries_no_indication": "2",
        "injuries_unknown": "0", "crash_hour": "17", "crash_day_of_week": "5", "crash_month": "6",
        "latitude": "41.85", "longitude": "-87.70",
    })
    base.update(kw)
    return base


@pytest.fixture
def tiny_city(tmp_path):
    """Config pointing at tmp_path with two square districts and two beats."""
    cfg = load_config(base=tmp_path)
    cfg["city"] = {**cfg["city"], "expected_districts": 2}
    clean = cfg.paths.clean
    clean.mkdir(parents=True)
    d = gpd.GeoDataFrame({"district": np.array([1, 2], dtype="int16"), "label": ["1ST", "2ND"]},
                         geometry=[box(-87.80, 41.80, -87.65, 41.90), box(-87.65, 41.80, -87.55, 41.90)], crs=4326)
    d["area_km2"] = 1.0
    d["centroid_lat"], d["centroid_lon"] = [41.85, 41.85], [-87.725, -87.60]
    d.to_parquet(clean / "districts.parquet")
    b = gpd.GeoDataFrame({"beat": np.array([111, 211], dtype="int16"), "district": np.array([1, 2], dtype="int16"),
                          "sector": ["1", "1"]}, geometry=list(d.geometry), crs=4326)
    b.to_parquet(clean / "beats.parquet")
    return cfg


def _run_crashes(cfg, rows):
    raw = cfg.paths.raw_dir("crashes")
    raw.mkdir(parents=True)
    pd.DataFrame(rows)[HEADER].rename(columns=str.upper).to_csv(raw / "crashes.csv", index=False)
    q = C.clean_crashes(cfg, raw, cfg.paths.clean)
    return pd.read_parquet(cfg.paths.clean / "crashes.parquet"), q


def test_crash_cleaning_rules(tiny_city):
    rows = [
        _row(crash_record_id="ok"),
        _row(crash_record_id="ok"),                                     # exact duplicate row
        _row(crash_record_id="dup_id", date_police_notified="06/01/2023 06:00:00 PM"),
        _row(crash_record_id="dup_id", date_police_notified="06/01/2023 07:00:00 PM", injuries_total="1",
             injuries_non_incapacitating="1", most_severe_injury="NONINCAPACITATING INJURY"),
        _row(crash_record_id="zero", latitude="0", longitude="0"),
        _row(crash_record_id="nocoord", latitude="", longitude="", beat_of_occurrence="211"),
        _row(crash_record_id="faraway", latitude="40.0", longitude="-80.0"),
        _row(crash_record_id="outside_poly", latitude="41.95", longitude="-87.70"),  # in bbox, far from polygons
        _row(crash_record_id="edge", latitude="41.8005", longitude="-87.70"),       # inside
        _row(crash_record_id="old", crash_date="01/01/2016 10:00:00 AM"),
        _row(crash_record_id="future", crash_date="01/01/2099 10:00:00 AM"),
        _row(crash_record_id="badspeed", posted_speed_limit="99"),
        _row(crash_record_id="dst", crash_date="11/05/2023 01:30:00 AM", crash_hour="1", crash_day_of_week="1",
             crash_month="11"),
        _row(crash_record_id="badhour", crash_hour="3"),
        _row(crash_record_id="fatal", injuries_total="1", injuries_fatal="1", most_severe_injury="FATAL"),
    ]
    df, q = _run_crashes(tiny_city, rows)
    ids = set(df["crash_record_id"])
    assert ids == {"ok", "dup_id", "zero", "nocoord", "faraway", "outside_poly", "edge", "badspeed", "dst",
                   "badhour", "fatal"}
    assert df["crash_record_id"].is_unique
    r = df.set_index("crash_record_id")
    # latest police notification wins for duplicate ids
    assert r.loc["dup_id", "injury_crash"] == 1
    # invalid coordinates are nulled and flagged, the row stays
    for i in ("zero", "nocoord", "faraway", "outside_poly"):
        assert not r.loc[i, "geo_valid"] and pd.isna(r.loc[i, "latitude"]), i
    assert r.loc["edge", "geo_valid"] and r.loc["edge", "district"] == 1
    # district falls back to the beat when coordinates are missing
    assert r.loc["nocoord", "district"] == 2 and r.loc["nocoord", "district_source"] == "beat"
    assert pd.isna(r.loc["badspeed", "posted_speed_limit"])
    assert r.loc["badhour", "crash_hour"] == 17                      # recomputed from crash_date
    assert r.loc["dst", "crash_ts_utc"] == pd.Timestamp("2023-11-05 06:30", tz="UTC")
    assert r.loc["fatal", "fatal_crash"] == 1 and r.loc["fatal", "injury_crash"] == 1
    assert (df["any_crash"] == 1).all()
    rules = {x.rule: x.rows for x in q.rules}
    assert rules["exact duplicate rows"] == 1
    assert rules["duplicate crash_record_id"] == 1
    assert rules["crash before citywide reporting"] == 1
    assert rules["crash date in the future"] == 1
    # and the cleaned table passes the same checks the real data must pass
    # (the near-duplicate-event share check is statistical; these synthetic rows share time and place on purpose)
    failed = [c for c in run_checks(tiny_city, "crashes") if not c.ok and "duplicate crash events" not in c.name]
    assert not failed, failed


def test_crash_schema_missing_required_column_fails(tiny_city):
    raw = tiny_city.paths.raw_dir("crashes")
    raw.mkdir(parents=True)
    pd.DataFrame([_row()]).drop(columns=["latitude"]).to_csv(raw / "crashes.csv", index=False)
    with pytest.raises(ValueError, match="required columns"):
        C.clean_crashes(tiny_city, raw, tiny_city.paths.clean)


def test_crash_schema_drift_is_reported(tiny_city):
    rows = [{**_row(), "private_property_i": "Y"}]
    raw = tiny_city.paths.raw_dir("crashes")
    raw.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(raw / "crashes.csv", index=False)
    q = C.clean_crashes(tiny_city, raw, tiny_city.paths.clean)
    drift = {x.rule: x for x in q.rules}["schema drift: new upstream columns"]
    assert drift.rows == 1 and "private_property_i" in drift.detail


# --------------------------------------------------------------------------- traffic / taxi / weather


def test_traffic_cleaning(tiny_city):
    raw = tiny_city.paths.raw_dir("traffic")
    raw.mkdir(parents=True)
    t0 = pd.Timestamp("2024-06-03 00:00")
    rows = []
    for k in range(6 * 24 * 14):  # two weeks of 10-min rows, two regions
        ts = t0 + pd.Timedelta(minutes=10 * k)
        for reg in (1, 2):
            rows.append({"time": ts.isoformat(), "region_id": reg, "speed": 25.0, "bus_count": 5, "num_reads": 50})
    df = pd.DataFrame(rows)
    df.loc[0, "speed"] = -1          # no estimate
    df.loc[2, "speed"] = 173.0       # outlier
    df = pd.concat([df, df.iloc[[5]]])  # duplicate
    df = df[~((df["region_id"] == 2) & (df["time"].str.startswith("2024-06-05T10")))]  # one-hour gap
    df.to_csv(raw / "region_2024-06-01.csv", index=False)
    pd.DataFrame({"region_id": [1, 2], "region": ["A", "B"], "description": ["", ""], "west": [-87.8, -87.7],
                  "east": [-87.7, -87.6], "south": [41.8, 41.8], "north": [41.9, 41.9]}).to_csv(raw / "regions.csv",
                                                                                              index=False)
    tiny_city["study_period"] = {**tiny_city["study_period"], "start": "2024-01-01"}
    q = C.clean_traffic(tiny_city, raw, tiny_city.paths.clean)
    out = pd.read_parquet(tiny_city.paths.clean / "traffic_region_hour.parquet")
    rules = {x.rule: x.rows for x in q.rules}
    assert rules["exact duplicate rows"] == 1
    assert rules["speed <= 0 (no estimate)"] == 1
    assert rules["speed > 80 mph (sensor/estimation error)"] == 1
    assert rules["region-hours without a valid speed"] == 1
    assert out["speed"].between(0.1, 80).all()
    assert out["was_imputed"].sum() == 1
    assert not out.duplicated(["region_id", "hour_utc"]).any()


def test_taxi_cleaning_zero_fills_grid(tiny_city):
    raw = tiny_city.paths.raw_dir("taxi")
    raw.mkdir(parents=True)
    pd.DataFrame({"area": [1, 1, 5, None, 99], "ts": ["2024-06-03T08:00:00", "2024-06-03T08:15:00",
                                                       "2024-06-03T10:45:00", "2024-06-03T09:00:00",
                                                       "2024-06-03T09:00:00"],
                  "trips": [3, 2, 1, 7, 1]}).to_csv(raw / "pickup_2024-06-01.csv", index=False)
    tiny_city["study_period"] = {**tiny_city["study_period"], "start": "2024-01-01"}
    q = C.clean_taxi(tiny_city, raw, tiny_city.paths.clean)
    out = pd.read_parquet(tiny_city.paths.clean / "taxi_area_hour.parquet")
    assert len(out) == 77 * 3                       # 08:00, 09:00, 10:00 local -> 3 hours x 77 areas
    a1 = out[(out["area"] == 1)].set_index("hour_utc")["pickups"]
    assert a1.iloc[0] == 5 and a1.iloc[1] == 0      # 15-min slots summed, empty hour = 0
    rules = {x.rule: x.rows for x in q.rules}
    assert rules["trips with unknown community area"] == 7
    assert rules["community area outside 1..77"] == 1


def test_weather_cleaning_interpolates_short_gaps_only(tiny_city):
    raw = tiny_city.paths.raw_dir("weather")
    raw.mkdir(parents=True)
    hours = pd.date_range("2024-01-01", periods=48, freq="h")
    temp = np.linspace(0, 10, 48)
    temp_1 = temp.copy()
    temp_1[5:7] = np.nan        # 2 h gap -> interpolated
    temp_1[20:26] = np.nan      # 6 h gap -> left missing
    temp_1[40] = 99             # out of range -> nulled, then interpolated
    payload = []
    for t in (temp_1, temp):
        h = {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in hours]}
        for v in tiny_city.source("weather")["hourly"]:
            h[v] = [0.0] * 48
        h["temperature_2m"] = [None if np.isnan(x) else float(x) for x in t]
        h["weather_code"] = [3] * 48
        payload.append({"latitude": 41.85, "longitude": -87.7, "hourly": h})
    (raw / "weather_2024.json").write_text(json.dumps(payload))
    (raw / "locations.json").write_text(json.dumps({"district": [1, 2], "lat": [0, 0], "lon": [0, 0]}))
    tiny_city["study_period"] = {**tiny_city["study_period"], "start": "2024-01-01"}
    tiny_city["city"] = {**tiny_city["city"], "timezone": "UTC"}
    C.clean_weather(tiny_city, raw, tiny_city.paths.clean)
    out = pd.read_parquet(tiny_city.paths.clean / "weather_district_hour.parquet")
    d1 = out[out["district"] == 1].reset_index(drop=True)
    assert d1.loc[5:6, "temperature_2m"].notna().all() and d1.loc[5:6, "was_imputed"].eq(1).all()
    assert d1.loc[20:25, "temperature_2m"].isna().all()
    assert d1.loc[40, "temperature_2m"] < 50
    assert len(out) == 2 * 48 and not out.duplicated(["district", "hour_utc"]).any()


def test_fill_short_gaps():
    s = pd.Series([1.0, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, 8.0, np.nan])
    out = C.fill_short_gaps(s, 3)
    assert out[1] == 2.0                       # 1-step gap filled
    assert out[3:7].isna().all()               # 4-step gap untouched entirely
    assert np.isnan(out[8])                    # trailing gap not extrapolated
