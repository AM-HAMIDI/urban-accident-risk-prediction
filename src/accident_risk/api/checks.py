"""Two measurements behind the limits of the API, written to ``reports/api/``.

``crash_age``       test year scored with crash data that are 3 to 84 days old
``weather_source``  the same hours scored with the archive (ERA5) and with the forecast service, for the weeks both have.
                    The service returns its own analysis for past hours, so this shows the change of source, not the error
                    of a forecast made days ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import Config
from ..features import META, live_features
from ..harness.evaluate import binary_metrics
from ..harness.split import main_split
from .service import DAY, HOUR, RiskService
from .weather import COLUMNS, MAX_PAST_DAYS, WeatherProvider, download_forecast


def _out(cfg: Config):
    out = cfg.paths.root.parent / "reports" / "api"
    out.mkdir(parents=True, exist_ok=True)
    return out


def crash_age(cfg: Config, days=(3, 7, 14, 28, 56, 84)) -> pd.DataFrame:
    s = RiskService(cfg)
    first = next(iter(s.models.values())).features
    ys = [f"y_{t}_h{h}" for t, h in s.models]
    a, b = (pd.Timestamp(d, tz=s.tz) for d in cfg["harness"]["split"]["test"])
    cols = list(dict.fromkeys([*META, *(f.removesuffix("_late") for f in first), *ys]))
    df = pd.read_parquet(cfg.paths.features / "district_hour.parquet", columns=cols, filters=[
        ("hour_utc", ">=", a - (max(days) + 1) * DAY), ("hour_utc", "<", b + 2 * DAY)]).reset_index(drop=True)
    rows = []
    for d in days:
        X = live_features(df, 24 * d)
        for (target, h), m in s.models.items():
            sel = main_split(cfg).masks(df["hour_utc"], h, s.tz)["test"]
            y, p = df.loc[sel, f"y_{target}_h{h}"].astype(int), m.predict(X[sel])
            k = binary_metrics(y, p["p"])
            rows.append({"days_old": d, "target": target, "horizon_h": h, "test_pr_auc": k["pr_auc"], "brier": k["brier"],
                         "mean_predicted": p["p"].mean(), "observed": k["base_rate"],
                         "critical_share": (p["level"] == "Critical").mean()})
    t = pd.DataFrame(rows)
    t.to_csv(_out(cfg) / "crash_age.csv", index=False)
    return t


def weather_source(cfg: Config, download=download_forecast) -> pd.DataFrame:
    archive = RiskService(cfg)
    f = download(cfg, archive.shapes, MAX_PAST_DAYS)

    class Service(WeatherProvider):
        def frame(self, start, end):
            return f.loc[(f["hour_utc"] >= start) & (f["hour_utc"] <= end), COLUMNS]

    other = RiskService(cfg, weather=Service(cfg, archive.shapes))
    start, end = f["hour_utc"].min().floor("D") + DAY, archive.weather.archive_end.floor("D") - HOUR
    if start >= end:
        raise ValueError("the archive and the forecast service have no common weeks")
    x, z = archive._build(start, end), other._build(start, end)
    known = x["hour_utc"] < archive.crashes_until
    rows = []
    for (target, h), m in archive.models.items():
        p, q = m.predict(x), m.predict(z)
        row = {"target": target, "horizon_h": h, "from": start.date(), "to": end.date(), "mean_archive": p["p"].mean(),
               "mean_service": q["p"].mean(), "mean_abs_change": np.abs(p["p"] - q["p"]).mean(),
               "same_level": (p["level"] == q["level"]).mean()}
        if h == 1:
            y = (x["n_any" if target == "any" else "n_injury"] > 0)[known]
            row.update(pr_auc_archive=binary_metrics(y, p["p"][known])["pr_auc"],
                       pr_auc_service=binary_metrics(y, q["p"][known])["pr_auc"])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(_out(cfg) / "weather_source.csv", index=False)
    return t
