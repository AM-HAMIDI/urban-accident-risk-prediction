"""Phase 9: the API on a small synthetic city with the stored live models, and the match with training on real data."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import requests

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")
import shapely  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from accident_risk.api.app import create_app  # noqa: E402
from accident_risk.api.service import REASONS, RiskService  # noqa: E402
from accident_risk.api.weather import COLUMNS, WeatherProvider  # noqa: E402
from accident_risk.common import load_config, read_json  # noqa: E402
from accident_risk.features import WEATHER_VARS, live_features  # noqa: E402

REAL = load_config()
D = [1, 2, 3]
NOW = datetime(2026, 3, 20, 18, 30, tzinfo=timezone.utc)                  # Friday 13:30 in Chicago
UTC = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731


def weather(start, end, temperature=10.0):
    t = pd.date_range(start, end, freq="h", tz="UTC")
    df = pd.DataFrame({"district": np.tile(np.array(D, "int16"), len(t)), "hour_utc": np.repeat(t, len(D))})
    return df.assign(**{v: 0.0 for v in WEATHER_VARS}, was_imputed=0).assign(temperature_2m=temperature)[COLUMNS]


class Clock:
    now = NOW

    def __call__(self):
        return self.now


class Forecast:
    """Stands in for the forecast service."""
    def __init__(self):
        self.calls, self.fail, self.temperature = 0, False, 5.0

    def __call__(self, cfg, districts, past_days):
        self.calls += 1
        if self.fail:
            raise requests.ConnectionError("down")
        return weather("2026-03-10", "2026-03-24 23:00", self.temperature)


@pytest.fixture
def cfg(tmp_path):
    c = load_config(base=tmp_path)
    c["paths"] = {**c["paths"], "trained_models": str(REAL.paths.trained_models)}
    clean, feat = c.paths.clean, c.paths.features
    clean.mkdir(parents=True)
    feat.mkdir(parents=True)
    pd.DataFrame({"district": np.array(D, "int16"), "centroid_lat": 41.8, "centroid_lon": [-87.7, -87.6, -87.5],
                  "geometry": [shapely.to_wkb(shapely.box(-87.7 + i / 10, 41.8, -87.6 + i / 10, 41.9)) for i in range(3)]}
                 ).to_parquet(clean / "districts.parquet")
    pd.DataFrame({"district": [1, 2, 2, 3], "neighbour": [2, 1, 3, 2]}).to_parquet(clean / "district_adjacency.parquet")
    pd.DataFrame({"district": D, **{f: [5.0, 50.0, 500.0] for f in REASONS["size and road network"]}}
                 ).to_parquet(feat / "district_roads.parquet")
    t = pd.date_range("2021-12-10", "2021-12-31", freq="h", tz="UTC")
    p = pd.DataFrame({"district": np.tile(D, len(t)), "hour_utc": np.repeat(t, len(D))})
    local = p["hour_utc"].dt.tz_convert("America/Chicago")
    p.assign(hour=local.dt.hour, dow=local.dt.day_of_week, speed_typical=25.0, taxi_pickups_typical=3.0
             ).to_parquet(feat / "district_hour.parquet")
    write_crashes(c, "2026-03-20 05:00")
    weather("2026-01-01", "2026-03-15 23:00").to_parquet(clean / "weather_district_hour.parquet")
    return c


def write_crashes(c, last):
    """District d has d crashes every hour; the last one is an injury crash."""
    t = pd.date_range("2025-10-01", last, freq="h", tz="UTC")
    pd.concat([pd.DataFrame({"hour_utc": t, "district": d, "injury_crash": int(k == 0)}) for d in D for k in range(d)]
              ).to_parquet(c.paths.clean / "crashes.parquet")


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def forecast():
    return Forecast()


@pytest.fixture
def service(cfg, clock, forecast):
    shapes = pd.read_parquet(cfg.paths.clean / "districts.parquet")
    return RiskService(cfg, weather=WeatherProvider(cfg, shapes, download=forecast, now=clock), now=clock)


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


# --------------------------------------------------------------------------- contract
def test_predict(client):
    r = client.post("/predict", json={"district": 3, "start_time": "2026-03-20T16:20", "horizon": 3, "target": "injury"})
    a = r.json()
    assert r.status_code == 200, a
    assert (a["start_time"], a["end_time"]) == ("2026-03-20T16:00-05:00", "2026-03-20T19:00-05:00")   # full hour, local
    assert 0 <= a["risk_score"] <= 1 and a["model"] == "xgboost_injury_h3_live"
    assert a["data"]["weather"] == "forecast" and a["data"]["warnings"] == []
    assert len(a["reasons"]) == 5 and all((x["effect"] > 0) == (x["direction"] == "raises") for x in a["reasons"])
    assert a["inputs"]["temperature_c"] == 5.0 and a["inputs"]["crashes_per_day_last_known_week"] == 72.0


def test_default_is_the_current_hour(client):
    a = client.post("/predict", json={"district": 1}).json()
    assert a["start_time"] == "2026-03-20T13:00-05:00" and (a["horizon_hours"], a["target"]) == (1, "any")


def test_time_with_and_without_offset(client):
    get = lambda t: client.get("/ranking", params={"time": t}).json()["start_time"]  # noqa: E731
    assert get("2026-03-20T16:00") == get("2026-03-20T21:00Z") == get("2026-03-20T22:00+01:00")
    assert get("2026-03-08T02:30") == "2026-03-08T03:00-05:00"             # this local time does not exist


def test_ranking_map_and_predict_agree(client):
    q = {"time": "2026-03-21T08:00", "horizon": 1, "target": "any"}
    rank = client.get("/ranking", params=q).json()["ranking"]
    assert [r["rank"] for r in rank] == [1, 2, 3] and sorted(r["district"] for r in rank) == D
    assert [r["risk_score"] for r in rank] == sorted((r["risk_score"] for r in rank), reverse=True)
    geo = client.get("/risk-map", params=q).json()
    assert geo["type"] == "FeatureCollection" and [f["id"] for f in geo["features"]] == D
    assert {f["id"]: f["properties"] for f in geo["features"]} == {r["district"]: r for r in rank}
    assert all(shapely.geometry.shape(f["geometry"]).is_valid for f in geo["features"])
    one = client.post("/predict", json={"district": 2, "start_time": q["time"]}).json()
    assert one["risk_score"] == next(r["risk_score"] for r in rank if r["district"] == 2)
    assert len(client.get("/ranking", params={**q, "limit": 2}).json()["ranking"]) == 2


def test_trend_shows_crashes_only_when_known(client):
    p = client.get("/district/2/trend", params={"time": "2026-03-19T00:00", "hours_back": 48, "hours_ahead": 24}).json()["points"]
    assert len(p) == 73
    until = pd.Timestamp("2026-03-18 06:00", tz="UTC")                    # last crash hour ends 06:00, minus 48 h
    for x in p:
        end = pd.Timestamp(x["time"]) + pd.Timedelta(hours=1)
        assert x["observed_crashes"] == (2 if end <= until else None)


@pytest.mark.parametrize("call, code", [
    (lambda c: c.post("/predict", json={"district": 99}), 404),
    (lambda c: c.get("/district/99/trend"), 404),
    (lambda c: c.post("/predict", json={"district": 1, "horizon": 24}), 422),
    (lambda c: c.post("/predict", json={"district": 1, "when": "now"}), 422),
    (lambda c: c.get("/ranking", params={"horizon": 2}), 422),
    (lambda c: c.get("/ranking", params={"target": "fatal"}), 422),
    (lambda c: c.get("/ranking", params={"time": "soon"}), 422),
    (lambda c: c.get("/ranking", params={"time": "2030-01-01T00:00"}), 422),
    (lambda c: c.get("/ranking", params={"time": "2010-01-01T00:00"}), 422),
    (lambda c: c.get("/district/1/trend", params={"hours_back": 1000}), 422)])
def test_bad_requests(client, call, code):
    r = call(client)
    assert r.status_code == code and r.json()["detail"]


def test_last_answer_is_the_end_of_the_third_day(client):
    assert client.get("/health").json()["answers_until"] == "2026-03-23T23:00-05:00"
    assert client.get("/ranking", params={"time": "2026-03-23T23:00"}).status_code == 200
    assert client.get("/ranking", params={"time": "2026-03-24T00:00"}).status_code == 422


# --------------------------------------------------------------------------- data that are old, missing or replaced
def test_health(client, forecast, clock):
    a = client.get("/health").json()
    assert a["status"] == "ok" and a["problems"] == [] and len(a["models"]) == 4
    clock.now = NOW + timedelta(days=9)
    forecast.fail = True
    a = client.get("/health").json()
    assert a["status"] == "degraded" and len(a["problems"]) == 2


def test_old_crash_data_warn_and_then_refuse(cfg, client, clock):
    write_crashes(cfg, "2026-03-01")                                       # replaced while the API runs
    a = client.get("/ranking").json()
    assert "days old" in a["data"]["warnings"][0]
    fresh = client.post("/predict", json={"district": 3}).json()["inputs"]["crashes_per_day_last_known_week"]
    assert fresh == 72.0                                                   # the gap does not count as crash-free
    write_crashes(cfg, "2025-12-20")
    r = client.get("/ranking")
    assert r.status_code == 503 and "update -s crashes" in r.json()["detail"]
    assert client.get("/ranking", params={"time": "2026-01-20T12:00"}).status_code == 200


def test_without_forecast_only_the_archive_is_answered(client, forecast):
    forecast.fail = True
    assert client.get("/ranking").status_code == 503
    r = client.get("/ranking", params={"time": "2026-03-10T12:00"})
    assert r.status_code == 200 and r.json()["data"]["weather"] == "observed"
    assert client.get("/ranking", params={"time": "2026-03-15T18:00"}).status_code == 200   # last, partial archive day


def test_forecast_is_reused_renewed_in_the_background_and_kept_when_the_service_fails(service, forecast, clock, monkeypatch):
    monkeypatch.setattr("accident_risk.api.weather.RETRY_AFTER_S", 0)
    now = lambda: service.predict(1, service.to_hour(None), "any", 1)  # noqa: E731
    now()
    now()
    assert forecast.calls == 1
    clock.now, forecast.temperature = NOW + timedelta(minutes=70), 25.0
    assert now()["inputs"]["temperature_c"] == 5.0                         # answered at once with the old one
    service.weather.thread.join(5)
    assert now()["inputs"]["temperature_c"] == 25.0
    clock.now, forecast.fail = clock.now + timedelta(hours=5), True
    now()
    service.weather.thread.join(5)
    assert "older forecast" in now()["data"]["warnings"][0]
    clock.now += timedelta(hours=8)
    with pytest.raises(RuntimeError, match="cannot be reached"):
        now()


def test_every_feature_belongs_to_one_reason(service):
    named = [f for v in REASONS.values() for f in v]
    assert len(named) == len(set(named))
    for m in service.models.values():
        assert set(m.features) == set(named)


# --------------------------------------------------------------------------- real data
@pytest.mark.data
@pytest.mark.skipif(not (REAL.paths.features / "district_hour.parquet").exists(), reason="no feature table")
@pytest.mark.parametrize("day", ["2025-06-20", "2025-11-02", "2025-12-24"])
def test_same_features_as_in_training(day):
    """No difference between training and serving: summer, end of daylight saving time, holiday."""
    built = read_json(REAL.paths.features / "feature_meta.json")["clean_versions"]
    now = read_json(REAL.paths.clean / "manifest.json")["sources"]
    if any(built[s] != now[s]["version"] for s in ("crashes", "weather")):
        pytest.skip("crashes or weather were updated after the feature table was built (run: accident-risk features)")
    s = RiskService(REAL)
    X = s.block(UTC(day)).X
    t = pd.read_parquet(REAL.paths.features / "district_hour.parquet", filters=[
        ("hour_utc", ">=", UTC(day) - pd.Timedelta(days=4)), ("hour_utc", "<", UTC(day) + pd.Timedelta(days=1))])
    t = live_features(t.reset_index(drop=True), 72)
    t = t[t["hour_utc"] >= UTC(day)].reset_index(drop=True)
    assert len(X) == 24 * 22
    for f in next(iter(s.models.values())).features:
        np.testing.assert_array_equal(X[f].to_numpy("float64"), t[f].to_numpy("float64"), err_msg=f)
