"""Hourly weather per district for any hour the API can be asked about.

Past hours come from the cleaned ERA5 archive. Hours after its end come from the Open-Meteo forecast service, which has
the same variables in the same units and also covers the last weeks. After ``forecast_ttl_minutes`` a new one is loaded in
the background. When the service does not answer, the last forecast is used up to an age of ``forecast_max_age_hours``.
"""
from __future__ import annotations

import math
import threading
import time

import pandas as pd
import requests

from ..common import LOG, Config, utcnow
from ..features import WEATHER_VARS

COLUMNS = ["district", "hour_utc", *WEATHER_VARS, "was_imputed"]
MAX_PAST_DAYS = 92                       # limit of the forecast service
RETRY_AFTER_S = 60                       # pause after a failed download
ATTEMPTS = 3                             # per download, for a connection that breaks


class WeatherUnavailable(RuntimeError):
    pass


def download_forecast(cfg: Config, districts: pd.DataFrame, past_days: int) -> pd.DataFrame:
    """One request for all districts; ``districts`` has the columns district, centroid_lat, centroid_lon."""
    a = cfg["api"]
    params = {
        "latitude": ",".join(f"{v:.5f}" for v in districts["centroid_lat"]),
        "longitude": ",".join(f"{v:.5f}" for v in districts["centroid_lon"]),
        "hourly": ",".join(WEATHER_VARS), "timezone": "GMT", "past_days": past_days,
        "forecast_days": int(a["forecast_days"]) + 2}       # today counts, and local days end after UTC days
    for attempt in range(ATTEMPTS):
        try:
            r = requests.get(a["forecast_api"], params=params, timeout=(10, 45),
                             headers={"User-Agent": "accident-risk-api/0.1 (research)"})
            break
        except (requests.ConnectionError, requests.Timeout):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(1 + attempt)
    r.raise_for_status()
    payload = r.json()
    payload = payload if isinstance(payload, list) else [payload]
    if len(payload) != len(districts):
        raise ValueError(f"{len(payload)} locations in the answer, expected {len(districts)}")
    frames = []
    for d, p in zip(districts["district"], payload):
        f = pd.DataFrame(p["hourly"])
        frames.append(f.assign(district=d, hour_utc=pd.to_datetime(f["time"]).dt.tz_localize("UTC"), was_imputed=0))
    out = pd.concat(frames, ignore_index=True)[COLUMNS]
    complete = out.dropna().groupby("hour_utc")["district"].size() == len(districts)
    return out[out["hour_utc"].isin(complete.index[complete])].reset_index(drop=True)


class WeatherProvider:
    def __init__(self, cfg: Config, districts: pd.DataFrame, download=download_forecast, now=utcnow):
        self.cfg, self.districts, self.download, self.now = cfg, districts, download, now
        self.path = cfg.paths.clean / "weather_district_hour.parquet"
        self.lock, self.download_lock = threading.RLock(), threading.Lock()
        self.thread: threading.Thread | None = None
        self._mtime = None
        self._forecast: pd.DataFrame | None = None
        self._fetched_at = None                    # time of the last successful download
        self._failed_at = -math.inf                # monotonic time of the last failure
        self.error: str | None = None

    # ------------------------------------------------------------------ sources
    @property
    def archive_end(self) -> pd.Timestamp:
        """Last hour of the archive; read again when an update has replaced the file."""
        with self.lock:
            mtime = self.path.stat().st_mtime_ns
            if mtime != self._mtime:
                self._end = pd.read_parquet(self.path, columns=["hour_utc"])["hour_utc"].max()
                self._mtime = mtime
            return self._end

    def _age(self) -> float:
        """Seconds since the last successful download."""
        return (self.now() - self._fetched_at).total_seconds() if self._fetched_at else math.inf

    def _refresh(self) -> None:
        with self.download_lock:                   # one download at a time; answers go on meanwhile
            if self._age() <= 60 * self.cfg["api"]["forecast_ttl_minutes"] or not self._may_retry():
                return
            now = self.now()
            past = min(max((now - self.archive_end).days + 1, 1), MAX_PAST_DAYS)
            try:
                new = self.download(self.cfg, self.districts, past)
            except (requests.RequestException, ValueError, KeyError) as exc:
                self._failed_at, self.error = time.monotonic(), f"{type(exc).__name__}: weather service not usable"
                LOG.warning("weather forecast failed: %s", type(exc).__name__)
                return
            with self.lock:
                self._forecast, self._fetched_at, self.error = new, now, None
            LOG.info("weather forecast: %d hours up to %s", new["hour_utc"].nunique(), new["hour_utc"].max())

    def _may_retry(self) -> bool:
        return time.monotonic() - self._failed_at > RETRY_AFTER_S

    def forecast(self) -> pd.DataFrame:
        """The current forecast. A usable older one is returned at once and renewed in the background; only a caller
        who finds none at all waits for the download."""
        a, age = self.cfg["api"], self._age()
        if age > 3600 * a["forecast_max_age_hours"]:
            self._refresh()
        elif age > 60 * a["forecast_ttl_minutes"] and self._may_retry() and not self.download_lock.locked():
            self.thread = threading.Thread(target=self._refresh, daemon=True)
            self.thread.start()
        if self._age() > 3600 * a["forecast_max_age_hours"]:
            raise WeatherUnavailable("the weather forecast service cannot be reached")
        return self._forecast

    @property
    def forecast_version(self) -> str:
        """Changes with every new forecast."""
        return str(self._fetched_at)

    # ------------------------------------------------------------------ access
    def frame(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Rows of the hours start .. end (inclusive), without hours that no source has."""
        parts = []
        if start <= self.archive_end:
            parts.append(pd.read_parquet(self.path, columns=COLUMNS, filters=[("hour_utc", ">=", start),
                                                                              ("hour_utc", "<=", end)]))
        if end > self.archive_end:
            f = self.forecast()
            parts.append(f[(f["hour_utc"] > self.archive_end) & (f["hour_utc"] >= start) & (f["hour_utc"] <= end)])
        return pd.concat(parts, ignore_index=True)

    def status(self) -> dict:
        try:
            last = self.forecast()["hour_utc"].max()
        except WeatherUnavailable:
            last = None
        return {"observed_until": self.archive_end, "forecast_until": last, "forecast_fetched_at": self._fetched_at,
                "error": self.error}
