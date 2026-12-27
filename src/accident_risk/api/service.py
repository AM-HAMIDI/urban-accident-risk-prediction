"""Everything between a request and a stored model: which hours can be answered, their features, scores and reasons.

Features are built by the module that built the training table (:mod:`accident_risk.features`), so an hour of the past
gives the same row as in training (tested). Only the ``*_live`` models are used, also for past hours: the answer is what
the system would have said at that time, except that past hours use the observed weather.

Work is done in blocks of one UTC day, for all districts, and kept until the crash data or the forecast change.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from ..common import LOG, Config, utcnow
from ..features import FeatureInputs, build_feature_frame, live_features, load_profiles
from ..harness.store import StoredModel, load_model
from .weather import WeatherProvider, WeatherUnavailable

HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)

# SHAP values add up, so the features that describe one thing are reported as one reason
REASONS = {
    "time of day": ["hour", "hour_sin", "hour_cos", "is_rush_hour"],
    "day of the week": ["dow", "dow_sin", "dow_cos", "is_weekend"],
    "season": ["month"],
    "public holiday": ["is_holiday"],
    "recent crashes in the district": ["crash_7d_mean_late", "injury_7d_mean_late", "crash_lag168"],
    "recent crashes in neighbouring districts": ["neighbour_crash_7d_mean_late"],
    "size and road network": ["area_km2", "road_km_motorway", "road_km_primary", "road_km_secondary", "road_km_tertiary",
                              "road_km_residential", "road_km_other", "road_km_total", "road_density_km_per_km2",
                              "road_major_road_share", "road_intersection_density_per_km2"],
    "usual traffic speed": ["speed_typical"],
    "usual taxi demand": ["taxi_pickups_typical"],
    "temperature and humidity": ["w_temperature_2m", "w_relative_humidity_2m"],
    "rain": ["w_precipitation", "w_rain", "w_precip_3h", "w_is_wet"],
    "snow": ["w_snowfall", "w_snow_depth"],
    "wind": ["w_wind_speed_10m", "w_wind_gusts_10m"],
    "sky and weather type": ["w_cloud_cover", "w_weather_code", "w_imputed"],
}


class OutOfRange(ValueError):
    """The hour cannot be answered, now or later."""


class DataUnavailable(RuntimeError):
    """The hour could be answered if the data were there."""


class UnknownDistrict(KeyError):
    pass


@dataclass
class Block:
    """All districts of consecutive hours: features, observed crash counts, and scores as they are asked for."""
    X: pd.DataFrame
    scores: dict

    def hours(self) -> set:
        return set(self.X["hour_utc"].unique())


class RiskService:
    def __init__(self, cfg: Config, weather: WeatherProvider | None = None, now=utcnow, cache_days: int = 64):
        self.cfg, self.now, self.cache_days = cfg, now, cache_days
        self.api = cfg["api"]
        self.tz = cfg["city"]["timezone"]
        clean, feat = cfg.paths.clean, cfg.paths.features
        self.models: dict[tuple[str, int], StoredModel] = {}
        base = cfg["selection"]["baseline"]
        for target, h in cfg["selection"]["tasks"]:
            m = load_model(cfg.paths.trained_models / f"{base}_{target}_h{h}_live")
            if not m.card.get("live") or m.card["crash_delay_hours"] != cfg["features"]["crash_delay_hours"]:
                raise ValueError(f"{m.card['name']} was not trained for the crash delay in config.yaml")
            self.models[(target, int(h))] = m
        self.shapes = pd.read_parquet(clean / "districts.parquet").sort_values("district").reset_index(drop=True)
        self.districts = self.shapes["district"].astype(int).tolist()
        self.static = {"adjacency": pd.read_parquet(clean / "district_adjacency.parquet"),
                       "roads": pd.read_parquet(feat / "district_roads.parquet"), "profiles": load_profiles(cfg)}
        self.weather = weather or WeatherProvider(cfg, self.shapes, now=now)
        self.crash_path = clean / "crashes.parquet"
        self.lock = threading.RLock()
        self._crash_mtime = None
        self._blocks: OrderedDict[tuple, Block] = OrderedDict()
        self.geometry = self._geometry()
        self.crashes()
        self.started_at = now()

    # ------------------------------------------------------------------ data
    def crashes(self) -> pd.DataFrame:
        """Crash hours per district; read again when an update has replaced the file."""
        with self.lock:
            mtime = self.crash_path.stat().st_mtime_ns
            if mtime != self._crash_mtime:
                c = pd.read_parquet(self.crash_path, columns=["hour_utc", "district", "injury_crash"])
                self._crashes = c.dropna(subset=["hour_utc", "district"]).sort_values("hour_utc", ignore_index=True)
                self._crash_mtime = mtime
                LOG.info("crash data up to %s", self._crashes["hour_utc"].iloc[-1])
            return self._crashes

    @property
    def crashes_until(self) -> pd.Timestamp:
        """End of the last hour with complete reports. The newest reports of a download are still incomplete."""
        return self.crashes()["hour_utc"].iloc[-1] + HOUR - self.api["crash_complete_hours"] * HOUR

    @property
    def first_hour(self) -> pd.Timestamp:
        start = pd.Timestamp(self.cfg["study_period"]["start"], tz=self.tz).tz_convert("UTC")
        return (start + 7 * DAY).ceil("h")

    @property
    def last_hour(self) -> pd.Timestamp:
        """Last hour of the last forecast day, in local days."""
        day = pd.Timestamp(self.now()).tz_convert(self.tz).tz_localize(None).floor("D")
        return (day + (self.api["forecast_days"] + 1) * DAY).tz_localize(self.tz).tz_convert("UTC") - HOUR

    def to_hour(self, t: datetime | None) -> pd.Timestamp:
        """Start of the hour in UTC. A time without offset is local time of the city; None is now."""
        if t is None:
            return pd.Timestamp(self.now()).floor("h")
        try:
            t = pd.Timestamp(t)
            if t.tzinfo is None:
                t = t.tz_localize(self.tz, ambiguous=True, nonexistent="shift_forward")
            t = t.tz_convert("UTC").floor("h")
        except (ValueError, OverflowError) as exc:
            raise OutOfRange(f"not a usable time: {exc}") from exc
        if not self.first_hour <= t <= self.last_hour:
            raise OutOfRange(f"time must lie between {self.local(self.first_hour)} and {self.local(self.last_hour)}")
        return t

    def local(self, t) -> str | None:
        return None if t is None else pd.Timestamp(t).tz_convert(self.tz).isoformat(timespec="minutes")

    def crash_age_days(self, t: pd.Timestamp) -> float:
        return max(0.0, (t - self.crashes_until) / DAY)

    # ------------------------------------------------------------------ features and scores
    def _build(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Live feature rows of the hours start .. end, with the observed counts ``n_any`` and ``n_injury``."""
        delay = int(self.cfg["features"]["crash_delay_hours"])
        known = self.crashes_until
        first = min(start - delay * HOUR, known)                          # oldest row that live_features looks up
        c = self.crashes()
        c = c[(c["hour_utc"] >= first - 169 * HOUR) & (c["hour_utc"] <= end)]
        try:
            weather = self.weather.frame(start - 2 * HOUR, end)             # rain of the last three hours is a feature
        except WeatherUnavailable as exc:
            raise DataUnavailable(str(exc)) from exc
        inp = FeatureInputs(districts=self.districts, crashes=c, weather=weather, **self.static)
        df, _ = build_feature_frame(inp, self.cfg, start=first, end=end)
        X = live_features(df, delay, known)
        have = weather.groupby("hour_utc")["district"].size()
        X = X[(X["hour_utc"] >= start) & X["hour_utc"].isin(have.index[have == len(self.districts)])]
        return X.reset_index(drop=True)

    def block(self, t: pd.Timestamp) -> Block:
        """The block of the UTC day of ``t``. Raises when the data for ``t`` are missing."""
        age = self.crash_age_days(t)
        if age > self.api["crash_age_max_days"]:
            raise DataUnavailable(f"the crash data are {age:.0f} days old at that time, more than "
                                  f"{self.api['crash_age_max_days']}; run `accident-risk update -s crashes`")
        with self.lock:
            day = t.floor("D")
            end = day + 23 * HOUR
            version = None
            if end > self.weather.archive_end:
                try:
                    self.weather.forecast()
                except WeatherUnavailable as exc:
                    if t > self.weather.archive_end:
                        raise DataUnavailable(str(exc)) from exc
                    end = self.weather.archive_end
                version = self.weather.forecast_version
            key = (day, end, self._crash_version(), self.weather.archive_end, version)
            b = self._blocks.get(key)
            if b is None:
                b = self._blocks[key] = Block(self._build(day, end), {})
                while len(self._blocks) > self.cache_days:
                    self._blocks.popitem(last=False)
            self._blocks.move_to_end(key)
            if t not in b.hours():
                raise DataUnavailable(f"no weather for {self.local(t)}; run `accident-risk update -s weather`")
            return b

    def _crash_version(self) -> int:
        self.crashes()
        return self._crash_mtime

    def score(self, t: pd.Timestamp, target: str, horizon: int) -> pd.DataFrame:
        """One row per district for the hour ``t``: district, risk_score, level, alert, observed crash count, features."""
        b = self.block(t)
        with self.lock:
            s = b.scores.get((target, horizon))
            if s is None:
                s = b.scores[(target, horizon)] = self.models[(target, horizon)].predict(b.X)
        rows = b.X["hour_utc"] == t
        return b.X[rows].assign(risk_score=s["p"], level=s["level"], alert=s["alert"]).reset_index(drop=True)

    # ------------------------------------------------------------------ answers
    def data_info(self, t: pd.Timestamp) -> dict:
        age = self.crash_age_days(t)
        warnings = []
        if age > self.api["crash_age_warn_days"]:
            warnings.append(f"The newest complete crash data are {age:.0f} days old at that time. "
                            "The newest complete week is used.")
        forecast = bool(t > self.weather.archive_end)
        if forecast and self.weather.error:
            warnings.append("The weather service does not answer. An older forecast is used.")
        return {"weather": "forecast" if forecast else "observed", "crash_data_until": self.local(self.crashes_until),
                "crash_data_age_days": round(age, 1), "warnings": warnings}

    def header(self, t: pd.Timestamp, target: str, horizon: int) -> dict:
        return {"target": target, "horizon_hours": horizon, "start_time": self.local(t),
                "end_time": self.local(t + horizon * HOUR), "model": self.models[(target, horizon)].card["name"],
                "data": self.data_info(t)}

    def check_district(self, district: int) -> None:
        if district not in self.districts:
            raise UnknownDistrict(district)

    def predict(self, district: int, t: pd.Timestamp, target: str, horizon: int, reasons: int = 5) -> dict:
        self.check_district(district)
        s = self.score(t, target, horizon)
        r = s[s["district"] == district]
        shap = self.models[(target, horizon)].adapter.explain(r).iloc[0].drop("bias")
        effect = {k: float(shap[[f for f in v if f in shap]].sum()) for k, v in REASONS.items()}
        top = sorted(effect.items(), key=lambda kv: -abs(kv[1]))[:reasons]
        r = r.iloc[0]
        num = lambda c: None if pd.isna(r[c]) else round(float(r[c]), 2)  # noqa: E731
        return {**self.header(t, target, horizon), "district": district, **self._risk(r),
                "reasons": [{"factor": k, "effect": round(v, 3), "direction": "raises" if v > 0 else "lowers"}
                            for k, v in top],
                "inputs": {"temperature_c": num("w_temperature_2m"), "precipitation_mm": num("w_precipitation"),
                           "snowfall_cm": num("w_snowfall"), "wind_gusts_kmh": num("w_wind_gusts_10m"),
                           "usual_speed_mph": num("speed_typical"), "usual_taxi_pickups": num("taxi_pickups_typical"),
                           "crashes_per_day_last_known_week": round(24 * float(r["crash_7d_mean_late"]), 1)}}

    @staticmethod
    def _risk(r) -> dict:
        return {"risk_score": round(float(r["risk_score"]), 4), "level": r["level"], "alert": bool(r["alert"])}

    def ranking(self, t: pd.Timestamp, target: str, horizon: int, limit: int | None = None) -> dict:
        s = self.score(t, target, horizon).sort_values(["risk_score", "district"], ascending=[False, True])
        rows = [{"rank": i, "district": int(r["district"]), **self._risk(r)} for i, (_, r) in enumerate(s.iterrows(), 1)]
        return {**self.header(t, target, horizon), "ranking": rows[:limit]}

    def risk_map(self, t: pd.Timestamp, target: str, horizon: int) -> dict:
        ranks = self.ranking(t, target, horizon)
        rows = {r["district"]: r for r in ranks.pop("ranking")}
        return {"type": "FeatureCollection", "properties": ranks, "features": [
            {"type": "Feature", "id": d, "geometry": self.geometry[d], "properties": rows[d]} for d in self.districts]}

    def trend(self, district: int, t: pd.Timestamp, target: str, horizon: int, back: int, ahead: int) -> dict:
        """Hours before and after ``t``. The hours before it carry the observed number of crashes where it is known."""
        self.check_district(district)
        head = self.header(t, target, horizon)
        hours = pd.date_range(max(t - back * HOUR, self.first_hour), min(t + ahead * HOUR, self.last_hour), freq="h")
        self.block(t)                                                       # an error here is an error of the request
        points = []
        for x in hours:
            try:
                s = self.score(x, target, horizon)
            except DataUnavailable:
                continue
            r = s[s["district"] == district].iloc[0]
            seen = x + HOUR <= self.crashes_until
            points.append({"time": self.local(x), **self._risk(r),
                           "observed_crashes": int(r["n_injury" if target == "injury" else "n_any"]) if seen else None})
        return {**head, "district": district, "points": points}

    def health(self) -> dict:
        w, now = self.weather.status(), pd.Timestamp(self.now())
        age = self.crash_age_days(now)
        problems = []
        if w["forecast_until"] is None:
            problems.append("no weather forecast: hours after the end of the archive cannot be answered")
        elif w["error"]:
            problems.append("the weather service does not answer, an older forecast is used")
        if age > self.api["crash_age_max_days"]:
            problems.append("the crash data are too old: current hours cannot be answered")
        elif age > self.api["crash_age_warn_days"]:
            problems.append(f"the crash data are {age:.0f} days old")
        return {"status": "degraded" if problems else "ok", "problems": problems, "time": self.local(now),
                "started_at": self.local(self.started_at), "districts": len(self.districts),
                "answers_from": self.local(self.first_hour), "answers_until": self.local(self.last_hour),
                "crash_data_until": self.local(self.crashes_until), "crash_data_age_days": round(age, 1),
                "weather_observed_until": self.local(w["observed_until"]),
                "weather_forecast_until": self.local(w["forecast_until"]),
                "models": [{"name": m.card["name"], "target": t, "horizon_hours": h, "stored_at": m.card["stored_at"],
                            "weights_sha256": next(iter(m.card["files"].values()))["sha256"],
                            "trained_on": " to ".join(m.card["split"]["train"]),
                            "test_pr_auc": round(m.card["scores"]["test"]["pr_auc"], 4),
                            "no_skill_pr_auc": round(m.card["scores"]["test"]["base_rate"], 4)}
                           for (t, h), m in self.models.items()]}

    # ------------------------------------------------------------------ shapes
    def _geometry(self) -> dict[int, dict]:
        """GeoJSON shapes, simplified together so that neighbours keep a common border."""
        import geopandas as gpd
        import shapely

        geo = np.array([shapely.from_wkb(g) if isinstance(g, bytes) else g for g in self.shapes["geometry"]])
        g = gpd.GeoSeries(geo, crs=4326).to_crs(self.cfg["city"]["projected_crs"])
        g = gpd.GeoSeries(shapely.coverage_simplify(g.to_numpy(), 40), crs=g.crs).to_crs(4326)
        g = shapely.set_precision(g.to_numpy(), 1e-5, mode="pointwise")
        return {d: shapely.geometry.mapping(s) for d, s in zip(self.districts, g)}
