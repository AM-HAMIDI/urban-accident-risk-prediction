"""Verification of the clean datasets.

The same checks are used (1) by the pipeline after cleaning, (2) by the updater to reject a
bad upstream version before it replaces the current one, and (3) by ``pytest`` (test/).
Every check returns a ``Check``; a source passes when all its checks pass.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .common import Config, read_json, sha256, utcnow


@dataclass
class Check:
    source: str
    name: str
    ok: bool
    detail: str = ""


CHECKS: dict[str, list[tuple[str, Callable]]] = {}


def check(source: str, name: str):
    def deco(fn):
        CHECKS.setdefault(source, []).append((name, fn))
        return fn
    return deco


def _read(clean: Path, ref: Path, fname: str, columns=None):
    """Read a clean file from the directory under test, falling back to the reference dir."""
    path = clean / fname if (clean / fname).exists() else ref / fname
    if fname in ("districts.parquet", "beats.parquet", "community_areas.parquet", "roads_edges.parquet",
                 "roads_nodes.parquet", "traffic_regions.parquet"):
        import geopandas as gpd
        return gpd.read_parquet(path, columns=columns)
    return pd.read_parquet(path, columns=columns)


def _full_grid(df: pd.DataFrame, key: str) -> tuple[bool, str]:
    keys = df[key].nunique()
    hours = pd.date_range(df["hour_utc"].min(), df["hour_utc"].max(), freq="h")
    expected = keys * len(hours)
    return len(df) == expected, f"{len(df):,} rows, expected {keys} x {len(hours):,} = {expected:,}"


def _unique(df: pd.DataFrame, cols: list[str]) -> tuple[bool, str]:
    d = int(df.duplicated(cols).sum())
    return d == 0, f"{d} duplicated {tuple(cols)}"


# =========================================================================== boundaries


@check("boundaries", "exactly the expected number of districts")
def _(cfg, clean, ref):
    d = _read(clean, ref, "districts.parquet")
    exp = cfg["city"]["expected_districts"]
    return len(d) == exp and d["district"].is_unique, f"{len(d)} rows, {d['district'].nunique()} unique, expected {exp}"


@check("boundaries", "excluded districts removed")
def _(cfg, clean, ref):
    d = _read(clean, ref, "districts.parquet")
    bad = set(d["district"]) & set(cfg["city"]["excluded_districts"])
    return not bad, f"present: {sorted(bad)}"


@check("boundaries", "district geometries valid, non-empty, WGS84")
def _(cfg, clean, ref):
    d = _read(clean, ref, "districts.parquet")
    ok = bool(d.geometry.is_valid.all() and (~d.geometry.is_empty).all() and d.crs.to_epsg() == 4326)
    return ok, f"invalid={int((~d.geometry.is_valid).sum())}, crs={d.crs}"


@check("boundaries", "district centroids inside their polygon")
def _(cfg, clean, ref):
    import geopandas as gpd
    d = _read(clean, ref, "districts.parquet")
    pts = gpd.points_from_xy(d["centroid_lon"], d["centroid_lat"], crs=4326)
    inside = d.geometry.contains(gpd.GeoSeries(pts, index=d.index))
    return bool(inside.all()), f"{int((~inside).sum())} centroids outside"


@check("boundaries", "district adjacency symmetric and connected")
def _(cfg, clean, ref):
    a = _read(clean, ref, "district_adjacency.parquet")
    d = _read(clean, ref, "districts.parquet")
    pairs = set(zip(a["district"], a["neighbour"]))
    sym = all((b, x) in pairs for x, b in pairs)
    isolated = set(d["district"]) - set(a["district"])
    return sym and not isolated, f"symmetric={sym}, isolated={sorted(isolated)}"


@check("boundaries", "beats unique and mapped to a valid district")
def _(cfg, clean, ref):
    b = _read(clean, ref, "beats.parquet")
    d = _read(clean, ref, "districts.parquet")
    bad = ~b["district"].isin(d["district"])
    return bool(b["beat"].is_unique and not bad.any()), f"dupes={int(b['beat'].duplicated().sum())}, unmapped={int(bad.sum())}"


@check("boundaries", "77 unique valid community areas")
def _(cfg, clean, ref):
    c = _read(clean, ref, "community_areas.parquet")
    ok = len(c) == 77 and c["area"].is_unique and bool(c.geometry.is_valid.all())
    return ok, f"{len(c)} areas"


# =========================================================================== crashes

CRASH_COLS = ["crash_record_id", "crash_ts_utc", "crash_ts_local", "hour_utc", "latitude", "longitude", "geo_valid",
              "district", "posted_speed_limit", "injuries_total", "injuries_fatal", "any_crash", "injury_crash",
              "fatal_crash", "crash_hour", "crash_day_of_week", "crash_month", "num_units"]


def _crashes(clean, ref):
    return _read(clean, ref, "crashes.parquet", columns=CRASH_COLS)


@check("crashes", "crash_record_id unique and non-null")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    return bool(c["crash_record_id"].notna().all() and c["crash_record_id"].is_unique), \
        f"null={int(c['crash_record_id'].isna().sum())}, dupes={int(c['crash_record_id'].duplicated().sum())}"


@check("crashes", "no duplicate crash events (same time, place, units)")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    g = c[c["geo_valid"]]
    d = int(g.duplicated(["crash_ts_utc", "latitude", "longitude", "num_units", "injuries_total"]).sum())
    # a few genuine multi-crash pile-ups share time and place; more than 0.5 % signals re-ingestion
    share = d / max(len(g), 1)
    return share < 0.005, f"{d} identical (time, lat, lon, units, injuries) = {share:.3%}"


@check("crashes", "timestamps present, in reporting window, not in future")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    start = pd.Timestamp(cfg["study_period"]["crashes_start"]).tz_localize(cfg["city"]["timezone"])
    ok = (c["crash_ts_utc"].notna().all() and (c["crash_ts_local"] >= start).all()
          and (c["crash_ts_utc"] <= pd.Timestamp(utcnow())).all())
    return bool(ok), f"min={c['crash_ts_local'].min()}, max={c['crash_ts_local'].max()}"


@check("crashes", "hour_utc is the floored UTC timestamp")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    bad = int((c["hour_utc"] != c["crash_ts_utc"].dt.floor("h")).sum())
    return bad == 0, f"{bad} mismatches"


@check("crashes", "valid coordinates inside the city bounding box")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    bb = cfg["city"]["bbox"]
    g = c[c["geo_valid"]]
    inside = g["latitude"].between(bb["min_lat"], bb["max_lat"]) & g["longitude"].between(bb["min_lon"], bb["max_lon"])
    null_when_invalid = c.loc[~c["geo_valid"], ["latitude", "longitude"]].isna().all().all()
    return bool(inside.all() and null_when_invalid and g[["latitude", "longitude"]].notna().all().all()), \
        f"{int((~inside).sum())} valid points outside bbox; invalid rows have null coords={null_when_invalid}"


@check("crashes", "valid coordinates inside the district polygons (+buffer)")
def _(cfg, clean, ref):
    import geopandas as gpd
    c = _crashes(clean, ref)
    g = c[c["geo_valid"]]
    d = _read(clean, ref, "districts.parquet")
    crs = cfg["city"]["projected_crs"]
    city = d.to_crs(crs).union_all().buffer(cfg["city"]["boundary_buffer_m"] + 1)
    pts = gpd.GeoSeries(gpd.points_from_xy(g["longitude"], g["latitude"]), crs=4326).to_crs(crs)
    outside = int((~pts.within(city)).sum())
    return outside == 0, f"{outside} of {len(g):,} valid points outside"


@check("crashes", "district ids are valid districts")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    d = _read(clean, ref, "districts.parquet")
    bad = c["district"].notna() & ~c["district"].isin(d["district"])
    share = float(c["district"].notna().mean())
    return not bad.any() and share > 0.99, f"invalid={int(bad.sum())}, assigned share={share:.4f}"


@check("crashes", "numeric domains respected")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    problems = {
        "speed_limit": int((c["posted_speed_limit"].notna() & ~c["posted_speed_limit"].between(5, 70)).sum()),
        "injuries<0": int((c["injuries_total"] < 0).sum()),
        "hour": int((~c["crash_hour"].between(0, 23)).sum()),
        "weekday": int((~c["crash_day_of_week"].between(1, 7)).sum()),
        "month": int((~c["crash_month"].between(1, 12)).sum()),
    }
    return not any(problems.values()), str(problems)


@check("crashes", "severity labels consistent")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    ok = ((c["any_crash"] == 1).all() and (c["fatal_crash"] <= c["injury_crash"]).all()
          and (c.loc[c["injuries_total"].fillna(0) > 0, "injury_crash"] == 1).all())
    return bool(ok), f"injury share={c['injury_crash'].mean():.3f}, fatal={int(c['fatal_crash'].sum())}"


@check("crashes", "sorted by time")
def _(cfg, clean, ref):
    c = _crashes(clean, ref)
    return bool(c["crash_ts_utc"].is_monotonic_increasing), ""


# =========================================================================== roads


@check("roads", "edges unique, positive length, valid geometry")
def _(cfg, clean, ref):
    e = _read(clean, ref, "roads_edges.parquet")
    ok = (not e.duplicated(["u", "v", "key"]).any() and (e["length_m"] > 0).all()
          and e.geometry.is_valid.all() and e["highway"].notna().all())
    return bool(ok), f"{len(e):,} edges"


@check("roads", "edges inside the city")
def _(cfg, clean, ref):
    e = _read(clean, ref, "roads_edges.parquet")
    d = _read(clean, ref, "districts.parquet")
    crs = cfg["city"]["projected_crs"]
    city = d.to_crs(crs).union_all().buffer(cfg["city"]["boundary_buffer_m"] + 250)
    out = int((~e.to_crs(crs).intersects(city)).sum())
    return out == 0, f"{out} edges outside"


@check("roads", "edge endpoints exist as nodes")
def _(cfg, clean, ref):
    e = _read(clean, ref, "roads_edges.parquet", columns=["u", "v", "geometry"])
    n = _read(clean, ref, "roads_nodes.parquet", columns=["osmid", "geometry"])
    ids = set(n["osmid"])
    missing = int((~e["u"].isin(ids) | ~e["v"].isin(ids)).sum())
    return missing == 0 and n["osmid"].is_unique, f"{missing} edges with missing endpoints"


# =========================================================================== traffic


def _traffic(clean, ref):
    return _read(clean, ref, "traffic_region_hour.parquet")


@check("traffic", "unique (region, hour)")
def _(cfg, clean, ref):
    return _unique(_traffic(clean, ref), ["region_id", "hour_utc"])


@check("traffic", "complete region x hour grid")
def _(cfg, clean, ref):
    return _full_grid(_traffic(clean, ref), "region_id")


@check("traffic", "speeds present and in (0, 80] mph")
def _(cfg, clean, ref):
    t = _traffic(clean, ref)
    bad = int((t["speed"].isna() | (t["speed"] <= 0) | (t["speed"] > 80)).sum())
    return bad == 0, f"{bad} invalid speeds"


@check("traffic", "counts consistent (n_valid <= n_obs, non-negative)")
def _(cfg, clean, ref):
    t = _traffic(clean, ref)
    ok = (t["n_valid"] <= t["n_obs"]).all() and (t[["bus_count", "num_reads"]] >= 0).all().all()
    return bool(ok), ""


@check("traffic", "imputed share below 50 %")
def _(cfg, clean, ref):
    t = _traffic(clean, ref)
    s = float(t["was_imputed"].mean())
    return s < 0.5, f"imputed share {s:.3f}"


@check("traffic", "region boxes valid and inside the bounding box")
def _(cfg, clean, ref):
    r = _read(clean, ref, "traffic_regions.parquet")
    bb = cfg["city"]["bbox"]
    b = r.total_bounds
    ok = (r.geometry.is_valid.all() and b[0] >= bb["min_lon"] - 0.1 and b[2] <= bb["max_lon"] + 0.1
          and b[1] >= bb["min_lat"] - 0.1 and b[3] <= bb["max_lat"] + 0.1)
    return bool(ok), f"{len(r)} regions, bounds={np.round(b, 3).tolist()}"


# =========================================================================== taxi


def _taxi(clean, ref):
    return _read(clean, ref, "taxi_area_hour.parquet")


@check("taxi", "unique (area, hour)")
def _(cfg, clean, ref):
    return _unique(_taxi(clean, ref), ["area", "hour_utc"])


@check("taxi", "complete 77-area x hour grid")
def _(cfg, clean, ref):
    t = _taxi(clean, ref)
    ok, detail = _full_grid(t, "area")
    return ok and set(t["area"]) == set(range(1, 78)), detail


@check("taxi", "trip counts non-negative and non-null")
def _(cfg, clean, ref):
    t = _taxi(clean, ref)
    cols = [c for c in ("pickups", "dropoffs") if c in t.columns]
    ok = t[cols].notna().all().all() and (t[cols] >= 0).all().all()
    return bool(ok), f"columns={cols}"


# =========================================================================== weather


def _weather(clean, ref):
    return _read(clean, ref, "weather_district_hour.parquet")


@check("weather", "unique (district, hour)")
def _(cfg, clean, ref):
    return _unique(_weather(clean, ref), ["district", "hour_utc"])


@check("weather", "complete district x hour grid for all districts")
def _(cfg, clean, ref):
    w = _weather(clean, ref)
    d = _read(clean, ref, "districts.parquet")
    ok, detail = _full_grid(w, "district")
    return ok and set(w["district"]) == set(d["district"]), detail


@check("weather", "values in physical ranges, WMO codes")
def _(cfg, clean, ref):
    from .clean import WEATHER_RANGES, WMO_CODES
    w = _weather(clean, ref)
    bad = {v: int((w[v].notna() & ~w[v].between(lo, hi)).sum()) for v, (lo, hi) in WEATHER_RANGES.items()
           if v in w.columns}
    bad["weather_code"] = int((w["weather_code"].notna() & ~w["weather_code"].isin(WMO_CODES)).sum())
    return not any(bad.values()), str({k: v for k, v in bad.items() if v})


@check("weather", "missing values below 0.1 %")
def _(cfg, clean, ref):
    w = _weather(clean, ref)
    s = float(w[["temperature_2m", "precipitation"]].isna().any(axis=1).mean())
    return s < 0.001, f"missing share {s:.5f}"


# =========================================================================== manifest


def check_manifest(cfg: Config, clean: Path) -> list[Check]:
    m = read_json(clean / "manifest.json", {})
    out = []
    for source, entry in m.get("sources", {}).items():
        for f in entry.get("files", []):
            p = clean / f["file"]
            ok = p.exists() and sha256(p) == f["sha256"]
            out.append(Check(source, f"checksum {f['file']}", ok, "" if ok else "missing or changed"))
    return out


def run_checks(cfg: Config, source: str, clean: Path | None = None) -> list[Check]:
    ref = cfg.paths.clean
    clean = clean or ref
    res = []
    for name, fn in CHECKS.get(source, []):
        try:
            ok, detail = fn(cfg, clean, ref)
        except Exception as exc:  # noqa: BLE001 – a crashing check is a failed check
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        res.append(Check(source, name, bool(ok), detail))
    return res
