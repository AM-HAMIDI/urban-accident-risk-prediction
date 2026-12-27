"""The only connection between the dashboard and the rest of the system: HTTP requests to the API."""
from __future__ import annotations

import requests


class ApiError(RuntimeError):
    """Carries a message that can be shown to the user."""


class Api:
    def __init__(self, url: str, timeout: float = 90, session=None):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.session = session or requests.Session()
        if session is None:
            self.session.trust_env = False         # the API is ours and near: never go through a proxy of the computer

    def _call(self, method: str, path: str, **kw) -> dict:
        try:
            r = self.session.request(method, f"{self.url}{path}", timeout=self.timeout, **kw)
        except requests.RequestException as exc:
            raise ApiError(f"The API at {self.url} does not answer. Start it with `accident-risk serve`.") from exc
        if r.status_code >= 400:
            try:
                detail = r.json()["detail"]
            except (ValueError, KeyError, TypeError):
                detail = f"error {r.status_code}"
            raise ApiError(detail if isinstance(detail, str) else "The API refused a value of this request.")
        return r.json()

    def health(self) -> dict:
        return self._call("GET", "/health")

    def risk_map(self, time: str, horizon: int, target: str) -> dict:
        return self._call("GET", "/risk-map", params={"time": time, "horizon": horizon, "target": target})

    def predict(self, district: int, time: str, horizon: int, target: str) -> dict:
        return self._call("POST", "/predict", json={"district": district, "start_time": time, "horizon": horizon,
                                                    "target": target})

    def trend(self, district: int, time: str, horizon: int, target: str, back: int, ahead: int) -> dict:
        return self._call("GET", f"/district/{district}/trend", params={
            "time": time, "horizon": horizon, "target": target, "hours_back": back, "hours_ahead": ahead})
