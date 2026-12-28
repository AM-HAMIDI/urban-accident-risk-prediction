"""Phase 4b: the district x hour feature dataset.

One row per (district, hour bin ``t``), ``hour_utc`` = start of the bin. A prediction is made at
the start of the bin, so every feature may only use information available at that moment:

==========  ===================================================================================
group       features (row = district d, hour t)
==========  ===================================================================================
calendar    local hour, weekday, month, weekend, US federal holiday, rush hour, cyclic encodings
history     crashes in bin t-1, t-24, t-168; crashes / injury crashes in the past 24 h and 7 days
neighbours  crashes of the districts sharing a border with d in the past 24 h
road        static: km per road class, road density, major-road share, intersection density
traffic     region speeds of bin t-1 mapped to d, typical speed (profile), speed drop, imputed share
taxi        pickups mapped to d in bin t-1 and in the past 24 h, typical pickups (profile)
weather     ERA5 values of bin t (used as a forecast), precipitation of t-2..t, wet flag
==========  ===================================================================================

Targets ``y_<any|injury>_h<h>`` = 1 if at least one (injury) crash happens in bins t .. t+h-1,
i.e. in the next h hours; null where that window runs past the end of the data. The counts of
bin t itself (``n_any``, ``n_injury``) are labels, never features.

Typical speed / pickup profiles (median per district, local hour, weekday) use only data up to
``features.profile_until`` so they never contain validation or test years.

Rows are ordered by (hour_utc, district), so ``values.reshape(T, 22, F)`` gives the tensor that
graph models expect.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOG, Config, iso, read_json, sha256, utcnow, write_json
from .quality import QualityLog

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain", "snowfall", "snow_depth",
                "wind_speed_10m", "wind_gusts_10m", "cloud_cover", "weather_code"]
META = ["district", "hour_utc"]
PROFILES = {"traffic": "speed_typical", "taxi": "taxi_pickups_typical"}


# --------------------------------------------------------------------------- array helpers  [H, D]


def lag(x: np.ndarray, k: int) -> np.ndarray:
    """x[t-k] at row t (NaN for the first k rows)."""
    out = np.full(x.shape, np.nan, dtype="float64")
    out[k:] = x[:-k] if k else x
    return out


def past_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Sum of x[t-w .. t-1] at row t (NaN when the window starts before row 0 or touches NaN)."""
    valid = ~np.isnan(x)
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.where(valid, x, 0.0), axis=0)])
    cv = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(valid, axis=0)])
    out = np.full(x.shape, np.nan)
    out[w:] = cs[w:-1] - cs[:-w - 1]
    n = np.full(x.shape, -1.0)
    n[w:] = cv[w:-1] - cv[:-w - 1]
    out[n != w] = np.nan
    return out


def future_any(x: np.ndarray, h: int) -> np.ndarray:
    """1 if sum of x[t .. t+h-1] > 0, NaN when the window runs past the last row."""
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    out = np.full(x.shape, np.nan)
    n = x.shape[0] - h + 1
    if n > 0:
        out[:n] = (cs[h:] - cs[:-h] > 0).astype(float)
    return out


def pivot(df: pd.DataFrame, key: str, col: str, hours: pd.DatetimeIndex, keys) -> np.ndarray:
    """Long (key, hour_utc, col) -> dense [H, K] array aligned to ``hours`` and ``keys`` (NaN = absent)."""
    p = df.pivot_table(index="hour_utc", columns=key, values=col, aggfunc="first")
    return p.reindex(index=hours, columns=list(keys)).to_numpy(dtype="float64")


def profile(x: np.ndarray, local: pd.DatetimeIndex, until_mask: np.ndarray) -> np.ndarray:
    """Median per (column, local hour, weekday) over rows in ``until_mask``, broadcast to all rows."""
    slot = local.hour.to_numpy() * 7 + local.day_of_week.to_numpy()
    out = np.full(x.shape, np.nan)
    for s in np.unique(slot):
        rows = slot == s
        ref = x[rows & until_mask]
        if len(ref):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slot -> NaN
                out[rows] = np.nanmedian(ref, axis=0)
    return out


# --------------------------------------------------------------------------- inputs


LIVE_STATIC = "live_static"          # directory in trained_models/


@dataclass
class FeatureInputs:
    districts: list[int]
    crashes: pd.DataFrame            # hour_utc, district, injury_crash
    adjacency: pd.DataFrame          # district, neighbour
    roads: pd.DataFrame | None = None            # district_roads
    traffic: pd.DataFrame | None = None          # region_id, hour_utc, speed, was_imputed
    traffic_weights: pd.DataFrame | None = None  # region_id, district, w_dst
    taxi: pd.DataFrame | None = None             # area, hour_utc, pickups, city_feed_gap
    taxi_weights: pd.DataFrame | None = None     # area, district, w_src
    weather: pd.DataFrame | None = None          # district, hour_utc, WEATHER_VARS, was_imputed
    profiles: pd.DataFrame | None = None         # district, hour, dow, PROFILES; when traffic and taxi are not given
    versions: dict = field(default_factory=dict)


def load_inputs(cfg: Config) -> FeatureInputs:
    clean, feat = cfg.paths.clean, cfg.paths.features
    districts = sorted(pd.read_parquet(clean / "districts.parquet", columns=["district"])["district"].tolist())
    crashes = pd.read_parquet(clean / "crashes.parquet", columns=["hour_utc", "district", "injury_crash"])
    manifest = read_json(clean / "manifest.json", {"sources": {}})["sources"]
    return FeatureInputs(
        districts=districts,
        crashes=crashes,
        adjacency=pd.read_parquet(clean / "district_adjacency.parquet"),
        roads=pd.read_parquet(feat / "district_roads.parquet"),
        traffic=pd.read_parquet(clean / "traffic_region_hour.parquet",
                                columns=["region_id", "hour_utc", "speed", "was_imputed"]),
        traffic_weights=pd.read_parquet(feat / "traffic_district_weights.parquet"),
        taxi=pd.read_parquet(clean / "taxi_area_hour.parquet"),
        taxi_weights=pd.read_parquet(feat / "taxi_district_weights.parquet"),
        weather=pd.read_parquet(clean / "weather_district_hour.parquet", columns=["district", "hour_utc",
                                                                                 *WEATHER_VARS, "was_imputed"]),
        versions={k: v.get("version") for k, v in manifest.items()},
    )


# --------------------------------------------------------------------------- builder


def build_feature_frame(inp: FeatureInputs, cfg: Config, start: pd.Timestamp | None = None,
                        end: pd.Timestamp | None = None, q: QualityLog | None = None) -> tuple[pd.DataFrame, dict]:
    """Assemble the feature table; returns (frame, feature groups)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar

    from .clean import study_start_utc

    q = q or QualityLog("features")
    tz = cfg["city"]["timezone"]
    fcfg = cfg["features"]
    D = list(inp.districts)
    c = inp.crashes.dropna(subset=["district", "hour_utc"])
    c = c[c["district"].isin(D)]
    start = (start or study_start_utc(cfg)).floor("h")
    end = (end or c["hour_utc"].max()).floor("h")
    pad = 168
    hours_ext = pd.date_range(start - pd.Timedelta(hours=pad), end, freq="h", tz="UTC")
    hours = hours_ext[pad:]
    H = len(hours)
    local_ext = hours_ext.tz_convert(tz)
    local = local_ext[pad:]
    groups: dict[str, list[str]] = {}
    cols: dict[str, np.ndarray] = {}

    def add(group: str, name: str, arr_ext: np.ndarray, dtype="float32"):
        """Add an [H_ext, D] (or [H_ext] / [D]) array as a column, trimmed to the study grid."""
        a = np.asarray(arr_ext, dtype="float64")
        if a.ndim == 1 and len(a) == len(hours_ext):
            a = np.repeat(a[:, None], len(D), axis=1)
        elif a.ndim == 1 and len(a) == len(D):
            a = np.repeat(a[None, :], len(hours_ext), axis=0)
        cols[name] = a[pad:].ravel().astype(dtype)
        if group:
            groups.setdefault(group, []).append(name)

    # ---- crash counts [H_ext, D]
    di = {d: i for i, d in enumerate(D)}
    ti = pd.Series(np.arange(len(hours_ext)), index=hours_ext)
    c = c[(c["hour_utc"] >= hours_ext[0]) & (c["hour_utc"] <= hours_ext[-1])]
    r, k = ti.reindex(c["hour_utc"]).to_numpy(), c["district"].map(di).to_numpy()
    n_any = np.zeros((len(hours_ext), len(D)))
    n_inj = np.zeros_like(n_any)
    np.add.at(n_any, (r, k), 1)
    np.add.at(n_inj, (r, k), c["injury_crash"].fillna(0).to_numpy())

    # ---- calendar
    hol = USFederalHolidayCalendar().holidays(local_ext.min().tz_localize(None).normalize(),
                                              local_ext.max().tz_localize(None).normalize())
    hr, dow = local_ext.hour.to_numpy(), local_ext.day_of_week.to_numpy()
    rush = np.zeros(len(hours_ext), bool)
    for a, b in fcfg["rush_hours"]:
        rush |= (hr >= a) & (hr < b)
    weekend = dow >= 5
    holiday = local_ext.tz_localize(None).normalize().isin(hol)
    add("calendar", "hour", hr, "int8")
    add("calendar", "dow", dow, "int8")
    add("calendar", "month", local_ext.month.to_numpy(), "int8")
    add("calendar", "is_weekend", weekend, "int8")
    add("calendar", "is_holiday", holiday, "int8")
    add("calendar", "is_rush_hour", rush & ~weekend & ~holiday, "int8")
    add("calendar", "hour_sin", np.sin(2 * np.pi * hr / 24))
    add("calendar", "hour_cos", np.cos(2 * np.pi * hr / 24))
    add("calendar", "dow_sin", np.sin(2 * np.pi * dow / 7))
    add("calendar", "dow_cos", np.cos(2 * np.pi * dow / 7))

    # ---- history (past only)
    add("history", "crash_lag1", lag(n_any, 1))
    add("history", "crash_lag24", lag(n_any, 24))
    add("history", "crash_lag168", lag(n_any, 168))
    add("history", "crash_24h", past_sum(n_any, 24))
    add("history", "crash_7d_mean", past_sum(n_any, 168) / 168)
    add("history", "injury_24h", past_sum(n_inj, 24))
    add("history", "injury_7d_mean", past_sum(n_inj, 168) / 168)

    # ---- neighbours
    A = np.zeros((len(D), len(D)))
    for a, b in inp.adjacency[["district", "neighbour"]].itertuples(index=False):
        if a in di and b in di:
            A[di[a], di[b]] = 1
    nb24 = past_sum(n_any, 24) @ A.T
    add("neighbours", "neighbour_crash_24h", nb24)
    add("neighbours", "neighbour_crash_7d_mean", (past_sum(n_any, 168) @ A.T) / 168)

    # ---- road (static)
    if inp.roads is not None:
        rd = inp.roads.set_index("district").reindex(D)
        for col in rd.columns:
            if col in ("intersections",):
                continue
            add("road", col if col.startswith("road_") or col == "area_km2" else f"road_{col}", rd[col].to_numpy())

    until = pd.Timestamp(fcfg["profile_until"]).tz_localize(tz) + pd.Timedelta(days=1)
    until_mask = local_ext < until

    # ---- traffic (bin t-1)
    if inp.traffic is not None and inp.traffic_weights is not None:
        regions = sorted(inp.traffic["region_id"].unique())
        W = (inp.traffic_weights.pivot_table(index="region_id", columns="district", values="w_dst", aggfunc="sum")
             .reindex(index=regions, columns=D).fillna(0.0).to_numpy())
        S = pivot(inp.traffic, "region_id", "speed", hours_ext, regions) @ W
        I = pivot(inp.traffic, "region_id", "was_imputed", hours_ext, regions) @ W
        typical = profile(np.where(I < 0.5, S, np.nan), local_ext, until_mask)
        s1 = lag(S, 1)
        add("traffic", "speed_lag1", s1)
        add("traffic", "speed_typical", typical)
        add("traffic", "speed_drop", typical - s1)
        add("traffic", "speed_imputed_share_lag1", lag(I, 1))
        add("traffic", "traffic_available", ~np.isnan(s1), "int8")
        q.stats["traffic_available_share"] = round(float(np.mean(~np.isnan(s1[pad:]))), 4)

    # ---- taxi (bin t-1)
    if inp.taxi is not None and inp.taxi_weights is not None:
        areas = list(range(1, 78))
        tx = inp.taxi.copy()
        tx.loc[tx["city_feed_gap"].astype(bool), "pickups"] = np.nan  # outage, not a true zero
        W = (inp.taxi_weights.pivot_table(index="area", columns="district", values="w_src", aggfunc="sum")
             .reindex(index=areas, columns=D).fillna(0.0).to_numpy())
        P = pivot(tx, "area", "pickups", hours_ext, areas) @ W
        add("taxi", "taxi_pickups_lag1", lag(P, 1))
        add("taxi", "taxi_pickups_24h", past_sum(P, 24))
        add("taxi", "taxi_pickups_typical", profile(P, local_ext, until_mask))
        q.stats["taxi_available_share"] = round(float(np.mean(~np.isnan(lag(P, 1)[pad:]))), 4)

    # ---- typical speed and pickups from a finished table (the API has neither traffic nor taxi data of today)
    if inp.profiles is not None:
        slot = pd.MultiIndex.from_arrays([np.tile(D, len(hours_ext)), np.repeat(hr, len(D)), np.repeat(dow, len(D))])
        known = inp.profiles.set_index(["district", "hour", "dow"])
        for group, name in PROFILES.items():
            if name not in cols:
                add(group, name, known[name].reindex(slot).to_numpy(dtype="float64").reshape(-1, len(D)))

    # ---- weather (bin t, forecast)
    if inp.weather is not None:
        wx = {v: pivot(inp.weather, "district", v, hours_ext, D) for v in [*WEATHER_VARS, "was_imputed"]}
        for v in WEATHER_VARS:
            add("weather", f"w_{v}", wx[v])
        pr = wx["precipitation"]
        last3 = np.stack([lag(pr, 2), lag(pr, 1), pr])  # t-2 .. t, available hours only
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            add("weather", "w_precip_3h", np.where(np.isnan(last3).all(0), np.nan, np.nansum(last3, 0)))
        add("weather", "w_is_wet", (np.nan_to_num(pr) > 0.1) | (np.nan_to_num(wx["snowfall"]) > 0), "int8")
        add("weather", "w_imputed", np.nan_to_num(wx["was_imputed"]), "int8")

    # ---- labels and targets
    add("", "n_any", n_any, "int16")
    add("", "n_injury", n_inj, "int16")
    targets = {"any": n_any, "injury": n_inj}
    for t in fcfg["targets"]:
        for h in fcfg["horizons"]:
            y = future_any(targets[t], h)[pad:].ravel()
            cols[f"y_{t}_h{h}"] = pd.array(np.where(np.isnan(y), None, y), dtype="Int8")

    hour_col = pd.DatetimeIndex(np.repeat(hours.tz_convert(None).to_numpy(), len(D))).tz_localize("UTC")
    df = pd.DataFrame({"district": np.tile(np.array(D, dtype="int16"), H), "hour_utc": hour_col, **cols})
    q.rows_out = len(df)
    q.stats.update({"districts": len(D), "hours": H, "first_hour_utc": str(hours[0]), "last_hour_utc": str(hours[-1]),
                    "features": sum(len(v) for v in groups.values()),
                    **{f"positive_rate_{c_}": round(float(df[c_].mean()), 4) for c_ in df if c_.startswith("y_")}})
    LOG.info("features: %d rows x %d features", len(df), q.stats["features"])
    return df, groups


def target_columns(cfg: Config) -> list[str]:
    return [f"y_{t}_h{h}" for t in cfg["features"]["targets"] for h in cfg["features"]["horizons"]]


def build_features(cfg: Config) -> dict:
    """Alignment + feature table + metadata in dataset/features/; returns the metadata."""
    from .align import build_alignment
    from .clean import write_parquet
    from .quality import write_reports

    q = QualityLog("features")
    out = cfg.paths.features
    build_alignment(cfg, q)
    inp = load_inputs(cfg)
    q.rows_in = len(inp.crashes)
    df, groups = build_feature_frame(inp, cfg, q=q)
    path = out / "district_hour.parquet"
    write_parquet(df, path)
    prev = read_json(out / "feature_meta.json", {}) or {}
    meta = {
        "version": prev.get("version", 0) + 1,
        "built_at": iso(utcnow()),
        "rows": len(df),
        "first_hour_utc": q.stats["first_hour_utc"],
        "last_hour_utc": q.stats["last_hour_utc"],
        "clean_versions": inp.versions,
        "groups": groups,
        "targets": target_columns(cfg),
        "labels": ["n_any", "n_injury"],
        "meta": META,
        "sha256": sha256(path),
        "stats": q.stats,
    }
    write_json(out / "feature_meta.json", meta)
    write_reports([q], cfg.paths.reports / "features")
    return meta


# Not known at prediction time in live use: the newest crash counts (reports arrive days late), taxi pickups (published
# in batches) and traffic speeds (the feed stopped on 2026-04-30). Their typical profiles stay available.
NOT_LIVE = ["crash_lag1", "crash_lag24", "crash_24h", "injury_24h", "neighbour_crash_24h", "taxi_pickups_lag1",
            "taxi_pickups_24h", "speed_lag1", "speed_drop", "speed_imputed_share_lag1", "traffic_available"]
DELAYED = ["crash_7d_mean", "injury_7d_mean", "neighbour_crash_7d_mean"]


def live_features(df: pd.DataFrame, delay_hours: int, known_until: pd.Timestamp | None = None) -> pd.DataFrame:
    """The feature table as a live system can fill it: without :data:`NOT_LIVE`, and with the 7-day means as they were
    ``delay_hours`` ago. Those get the suffix ``_late``, so a model for live use refuses ordinary rows and the other
    way round.

    ``known_until`` is the end of the last hour whose crash reports are complete. Rows more than ``delay_hours`` after
    it use the newest complete week instead of counting the missing days as crash-free. ``crash_lag168`` steps back
    whole weeks until its hour is known.

    ``df`` must hold every hour of every district in the order (hour, district), and reach back to the values needed."""
    D = df["district"].nunique()
    hours = pd.DatetimeIndex(df["hour_utc"].iloc[::D])
    grid = len(df) == len(hours) * D and (df["hour_utc"].to_numpy().reshape(-1, D) == hours.to_numpy()[:, None]).all() \
        and (df["district"].to_numpy().reshape(-1, D) == df["district"].to_numpy()[:D]).all()
    if not grid or (np.diff(hours.to_numpy()) != np.timedelta64(1, "h")).any():
        raise ValueError("live_features needs every hour of every district, ordered by (hour, district)")
    h = np.arange(len(hours))
    delay = np.full(len(h), int(delay_hours))
    if known_until is not None:
        delay = np.maximum(delay, np.ceil((hours - known_until) / pd.Timedelta(hours=1)).astype(int))
    weeks = np.ceil((delay + 1) / 168).astype(int)                      # hour t-168*weeks is over at t-delay

    def take(col: str, src: np.ndarray) -> np.ndarray:
        x = df[col].to_numpy(dtype="float32").reshape(-1, D)
        return np.where((src >= 0)[:, None], x[np.maximum(src, 0)], np.nan).astype("float32").ravel()

    out = df.drop(columns=[*NOT_LIVE, *DELAYED], errors="ignore")
    if "crash_lag168" in df:
        out["crash_lag168"] = take("crash_lag168", h - 168 * (weeks - 1))
    return out.assign(**{f"{c}_late": take(c, h - delay) for c in DELAYED})


def load_profiles(cfg: Config) -> pd.DataFrame:
    """Typical speed and taxi pickups per district, local hour and weekday, read from the feature table. They are the
    same in every week, so two weeks of the table hold all of them. Without a feature table the stored copy is read."""
    f = cfg.paths.features / "district_hour.parquet"
    if not f.exists():
        return pd.read_parquet(cfg.paths.trained_models / LIVE_STATIC / "profiles.parquet")
    a = pd.Timestamp(cfg["features"]["profile_until"], tz="UTC")
    t = pd.read_parquet(f, columns=[*META, "hour", "dow", *PROFILES.values()],
                        filters=[("hour_utc", ">=", a - pd.Timedelta(days=15)), ("hour_utc", "<", a)])
    return t.drop_duplicates(["district", "hour", "dow"])[["district", "hour", "dow", *PROFILES.values()]]


def load_district_roads(cfg: Config) -> pd.DataFrame:
    f = cfg.paths.features / "district_roads.parquet"
    return pd.read_parquet(f if f.exists() else cfg.paths.trained_models / LIVE_STATIC / "district_roads.parquet")


def store_live_static(cfg: Config) -> list[Path]:
    """Copy the two inputs of the live models that never change next to the models. With them the API needs neither the
    feature table nor the hours of traffic and taxi downloads behind it."""
    out = cfg.paths.trained_models / LIVE_STATIC
    if not (cfg.paths.features / "district_hour.parquet").exists():
        raise FileNotFoundError("no feature table (run: accident-risk features)")
    out.mkdir(parents=True, exist_ok=True)
    tables = {"profiles.parquet": load_profiles(cfg), "district_roads.parquet": load_district_roads(cfg)}
    for name, t in tables.items():
        t.to_parquet(out / name, index=False)
    return [out / name for name in tables]


def live_feature_list(feats: list[str]) -> list[str]:
    """Names in the order of ``feats``, after :func:`live_features`."""
    return [f"{f}_late" if f in DELAYED else f for f in feats if f not in NOT_LIVE]


def check_features(df: pd.DataFrame, meta: dict) -> list:
    """Structural and leakage checks on a feature table (same Check objects as the data layer)."""
    from .validate import Check

    out = []

    def chk(name, ok, detail=""):
        out.append(Check("features", name, bool(ok), detail))

    n_d = df["district"].nunique()
    n_h = df["hour_utc"].nunique()
    chk("unique (district, hour)", not df.duplicated(["district", "hour_utc"]).any())
    chk("complete district x hour grid", len(df) == n_d * n_h, f"{len(df):,} rows = {n_d} x {n_h:,}")
    ordered = (df["hour_utc"].is_monotonic_increasing
               and bool((df.groupby("hour_utc", sort=False)["district"].diff().dropna() > 0).all()))
    chk("ordered by (hour, district)", ordered)
    feats = [f for g in meta["groups"].values() for f in g]
    dense = [f for g in ("calendar", "history", "neighbours", "road", "weather") for f in meta["groups"].get(g, [])]
    miss = {f: int(df[f].isna().sum()) for f in dense if df[f].isna().any()}
    chk("calendar / history / neighbour / road / weather features complete", not miss, str(miss)[:200])
    chk("no label or target among the features",
        not set(feats) & set(meta["targets"] + meta["labels"]), "")
    prev = df.groupby("district")["n_any"].shift(1)
    m = prev.notna()
    chk("crash_lag1 equals the previous hour's count", (df.loc[m, "crash_lag1"] == prev[m]).all())
    if "y_any_h1" in df:
        y = df["y_any_h1"].astype("float")
        chk("y_any_h1 == (crash in the current bin)", ((y == 1) == (df["n_any"] > 0))[y.notna()].all())
    for t in ("any", "injury"):
        hs = sorted(int(c.rsplit("h", 1)[1]) for c in meta["targets"] if c.startswith(f"y_{t}_"))
        for a, b in zip(hs, hs[1:]):
            ya, yb = df[f"y_{t}_h{a}"].astype("float"), df[f"y_{t}_h{b}"].astype("float")
            ok = (ya <= yb)[ya.notna() & yb.notna()].all()
            chk(f"y_{t}: longer horizon never lower ({a}h <= {b}h)", ok)
    if "y_injury_h1" in df and "y_any_h1" in df:
        chk("injury target implies any-crash target",
            (df["y_injury_h1"].astype("float") <= df["y_any_h1"].astype("float")).dropna().all())
    last = df["hour_utc"].max()
    for c in meta["targets"]:
        h = int(c.rsplit("h", 1)[1])
        na_hours = df.loc[df[c].isna(), "hour_utc"]
        ok = na_hours.empty or na_hours.min() > last - pd.Timedelta(hours=h)
        chk(f"{c} null only in the last {h - 1} h", ok, f"{len(na_hours)} null")
    return out


def load_features(cfg: Config, columns: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    meta = read_json(cfg.paths.features / "feature_meta.json")
    if meta is None:
        raise FileNotFoundError("no feature table yet: run `accident-risk features`")
    return pd.read_parquet(cfg.paths.features / "district_hour.parquet", columns=columns), meta


__all__ = ["FeatureInputs", "build_feature_frame", "build_features", "load_features", "load_inputs",
           "target_columns", "live_features", "live_feature_list", "load_profiles",
           "load_district_roads", "store_live_static", "lag", "past_sum", "future_any"]
