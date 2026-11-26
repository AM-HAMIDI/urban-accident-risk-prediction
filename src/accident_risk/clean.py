"""Phase 2 – ingestion, verification and cleaning: raw snapshot -> one clean Parquet per source.

Each ``clean_<source>(cfg, raw_dir, out_dir)`` returns a ``QualityLog`` that records every rule
with the number of affected rows.  Rows are only dropped when they are unusable for every later
use (no time stamp, duplicates, outside the reporting window); otherwise bad values are set to
null and flagged so that the decision stays visible downstream.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOG, Config, read_json, utcnow
from .quality import QualityLog

# --------------------------------------------------------------------------- shared helpers


def localize(ts: pd.Series, tz: str, log: QualityLog | None = None, what: str = "timestamps") -> pd.Series:
    """Naive local wall-clock time -> tz-aware local time with explicit DST handling.

    * ambiguous (fall-back hour, occurs twice): the first (daylight-time) occurrence is taken
    * nonexistent (spring-forward gap): shifted forward to the first valid instant
    """
    strict = ts.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    bad = strict.isna() & ts.notna()
    if bad.any():
        fixed = ts[bad].dt.tz_localize(tz, ambiguous=np.ones(int(bad.sum()), dtype=bool),
                                       nonexistent="shift_forward")
        strict = strict.copy()
        strict[bad] = fixed
        if log is not None:
            log.add(f"DST-ambiguous/nonexistent {what}", "fixed", int(bad.sum()),
                    "ambiguous -> first occurrence, nonexistent -> shifted forward")
    return strict


def hours_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start.floor("h"), end.floor("h"), freq="h", tz="UTC")


def study_start_utc(cfg: Config) -> pd.Timestamp:
    return pd.Timestamp(cfg["study_period"]["start"]).tz_localize(cfg["city"]["timezone"]).tz_convert("UTC")


def study_end_utc(cfg: Config) -> pd.Timestamp:
    end = cfg["study_period"].get("end")
    if end:
        return pd.Timestamp(end).tz_localize(cfg["city"]["timezone"]).tz_convert("UTC")
    return pd.Timestamp(utcnow())


def load_districts(cfg: Config):
    import geopandas as gpd
    return gpd.read_parquet(cfg.paths.clean / "districts.parquet")


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")  # GeoDataFrames are written as GeoParquet
    tmp.replace(path)


# =========================================================================== boundaries


def clean_boundaries(cfg: Config, raw: Path, out: Path) -> list[QualityLog]:
    import geopandas as gpd

    crs = cfg["city"]["projected_crs"]
    excluded = set(cfg["city"]["excluded_districts"])
    logs = []

    # ---- districts
    q = QualityLog("districts")
    d = gpd.read_file(raw / "districts.geojson")
    q.rows_in = len(d)
    d["district"] = pd.to_numeric(d["dist_num"], errors="coerce").astype("Int64")
    q.add("district number not numeric", "dropped", d["district"].isna().sum())
    d = d[d["district"].notna()]
    n_ex = d["district"].isin(excluded).sum()
    q.add("excluded district (31: airport/unincorporated)", "dropped", n_ex, f"excluded={sorted(excluded)}")
    d = d[~d["district"].isin(excluded)]
    invalid = (~d.geometry.is_valid).sum()
    d["geometry"] = d.geometry.make_valid()
    q.add("invalid polygon geometry", "fixed", invalid, "shapely make_valid")
    n_before = len(d)
    d = d.dissolve(by="district", as_index=False, aggfunc={"dist_label": "first"})
    q.add("multipart district polygons", "fixed", n_before - len(d), "dissolved by district number")
    d = d.rename(columns={"dist_label": "label"})[["district", "label", "geometry"]]
    d["district"] = d["district"].astype("int16")
    proj = d.to_crs(crs)
    d["area_km2"] = (proj.area / 1e6).round(3)
    cent = gpd.GeoSeries(proj.geometry.representative_point(), crs=crs).to_crs(4326)
    # representative_point is guaranteed inside the polygon (a centroid may not be)
    d["centroid_lat"], d["centroid_lon"] = cent.y.round(6), cent.x.round(6)
    d = d.sort_values("district").reset_index(drop=True)
    if len(d) != cfg["city"]["expected_districts"]:
        q.warn(f"expected {cfg['city']['expected_districts']} districts, found {len(d)}")
    q.rows_out = len(d)
    q.stats = {"districts": d["district"].tolist(), "total_area_km2": round(float(d["area_km2"].sum()), 1)}
    write_parquet(d, out / "districts.parquet")

    # ---- adjacency (shared border length) – used for the neighbour features and graph models
    proj = d.to_crs(crs).set_index("district")
    rows = []
    for a in proj.index:
        for b in proj.index:
            if a < b:
                shared = proj.loc[a, "geometry"].boundary.intersection(proj.loc[b, "geometry"].buffer(5))
                if shared.length > 50:  # metres; ignores corner contacts
                    rows += [(a, b, round(shared.length, 1)), (b, a, round(shared.length, 1))]
    adj = pd.DataFrame(rows, columns=["district", "neighbour", "shared_border_m"])
    isolated = sorted(set(d["district"]) - set(adj["district"]))
    if isolated:
        q.warn(f"districts without neighbours: {isolated}")
    q.add("adjacency pairs (shared border > 50 m)", "info", len(adj) // 2)
    write_parquet(adj, out / "district_adjacency.parquet")
    logs.append(q)

    # ---- beats
    q = QualityLog("beats")
    b = gpd.read_file(raw / "beats.geojson")
    q.rows_in = len(b)
    b["beat"] = pd.to_numeric(b["beat_num"], errors="coerce").astype("Int64")
    b["district"] = pd.to_numeric(b["district"], errors="coerce").astype("Int64")
    q.add("beat/district not numeric", "dropped", (b["beat"].isna() | b["district"].isna()).sum())
    b = b[b["beat"].notna() & b["district"].notna()]
    q.add("beats in excluded districts", "dropped", b["district"].isin(excluded).sum())
    b = b[~b["district"].isin(excluded)]
    invalid = (~b.geometry.is_valid).sum()
    b["geometry"] = b.geometry.make_valid()
    q.add("invalid polygon geometry", "fixed", invalid)
    n_before = len(b)
    b = b.dissolve(by="beat", as_index=False, aggfunc={"district": "first", "sector": "first"})
    q.add("duplicate / multipart beats", "fixed", n_before - len(b), "dissolved by beat number")
    b = b[["beat", "district", "sector", "geometry"]].astype({"beat": "int16", "district": "int16"})
    # cross-check: the beat's own district attribute vs. the polygon it lies in
    pts = gpd.GeoDataFrame(b[["beat", "district"]], geometry=b.to_crs(crs).representative_point(), crs=crs)
    j = gpd.sjoin(pts, d.to_crs(crs)[["district", "geometry"]].rename(columns={"district": "poly_district"}),
                  how="left", predicate="within")
    mism = (j["district"] != j["poly_district"]).sum()
    q.add("beat district != containing district polygon", "check", mism)
    if mism:
        q.warn(f"{mism} beats lie in a different district polygon than their attribute says")
    q.rows_out = len(b)
    write_parquet(b.sort_values("beat").reset_index(drop=True), out / "beats.parquet")
    logs.append(q)

    # ---- community areas (taxi data is reported per community area)
    q = QualityLog("community_areas")
    c = gpd.read_file(raw / "community_areas.geojson")
    q.rows_in = len(c)
    c["area"] = pd.to_numeric(c["area_numbe"], errors="coerce").astype("Int64")
    q.add("area number not numeric", "dropped", c["area"].isna().sum())
    c = c[c["area"].notna()]
    invalid = (~c.geometry.is_valid).sum()
    c["geometry"] = c.geometry.make_valid()
    q.add("invalid polygon geometry", "fixed", invalid)
    c = c.dissolve(by="area", as_index=False, aggfunc={"community": "first"})
    c = c.rename(columns={"community": "name"})[["area", "name", "geometry"]].astype({"area": "int16"})
    c["area_km2"] = (c.to_crs(crs).area / 1e6).round(3)
    if len(c) != 77:
        q.warn(f"expected 77 community areas, found {len(c)}")
    q.rows_out = len(c)
    write_parquet(c.sort_values("area").reset_index(drop=True), out / "community_areas.parquet")
    logs.append(q)
    return logs


# =========================================================================== crashes

CRASH_REQUIRED = [
    "crash_record_id", "crash_date", "latitude", "longitude", "beat_of_occurrence", "posted_speed_limit",
    "weather_condition", "lighting_condition", "roadway_surface_cond", "injuries_total", "injuries_fatal",
    "injuries_incapacitating", "injuries_non_incapacitating", "injuries_reported_not_evident",
    "most_severe_injury", "crash_hour", "crash_day_of_week", "crash_month",
]
# reference schema = the 49 columns of the export registered at project start
CRASH_REFERENCE = [
    "crash_record_id", "crash_date_est_i", "crash_date", "posted_speed_limit", "traffic_control_device",
    "device_condition", "weather_condition", "lighting_condition", "first_crash_type", "trafficway_type",
    "lane_cnt", "alignment", "roadway_surface_cond", "road_defect", "report_type", "crash_type",
    "intersection_related_i", "not_right_of_way_i", "hit_and_run_i", "damage", "date_police_notified",
    "prim_contributory_cause", "sec_contributory_cause", "street_no", "street_direction", "street_name",
    "beat_of_occurrence", "photos_taken_i", "statements_taken_i", "dooring_i", "work_zone_i", "work_zone_type",
    "workers_present_i", "num_units", "crash_month", "most_severe_injury", "injuries_total", "injuries_fatal",
    "injuries_incapacitating", "injuries_non_incapacitating", "injuries_reported_not_evident",
    "injuries_no_indication", "injuries_unknown", "crash_hour", "crash_day_of_week", "idot_control_no",
    "latitude", "longitude", "location",
]
CRASH_DROP = ["location"]  # duplicate of latitude/longitude as WKT
INJURY_LEVELS = {"FATAL", "INCAPACITATING INJURY", "NONINCAPACITATING INJURY"}
INJURY_COUNTS = ["injuries_fatal", "injuries_incapacitating", "injuries_non_incapacitating",
                 "injuries_reported_not_evident"]
TS_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def _parse_crash_ts(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, format=TS_FORMAT, errors="coerce")
    if out.isna().mean() > 0.5:  # API JSON/CSV variants use ISO 8601
        out = pd.to_datetime(s, errors="coerce", format="ISO8601")
    return out


def clean_crashes(cfg: Config, raw: Path, out: Path) -> QualityLog:
    import geopandas as gpd

    tz = cfg["city"]["timezone"]
    q = QualityLog("crashes")
    df = pd.read_csv(raw / "crashes.csv", engine="pyarrow")
    df.columns = [c.strip().lower() for c in df.columns]
    q.rows_in = len(df)

    # ---- schema
    missing_req = [c for c in CRASH_REQUIRED if c not in df.columns]
    if missing_req:
        raise ValueError(f"crashes: required columns missing upstream: {missing_req}")
    added = [c for c in df.columns if c not in CRASH_REFERENCE]
    removed = [c for c in CRASH_REFERENCE if c not in df.columns]
    q.add("schema drift: new upstream columns", "info", len(added), ", ".join(added))
    q.add("schema drift: missing reference columns", "info", len(removed), ", ".join(removed))
    df = df.drop(columns=[c for c in CRASH_DROP if c in df.columns])

    # ---- duplicates
    n = len(df)
    df = df.drop_duplicates()
    q.add("exact duplicate rows", "dropped", n - len(df))
    q.add("missing crash_record_id", "dropped", df["crash_record_id"].isna().sum())
    df = df[df["crash_record_id"].notna()]
    if "date_police_notified" in df.columns:
        df["date_police_notified"] = _parse_crash_ts(df["date_police_notified"].astype("string"))
        df = df.sort_values("date_police_notified", na_position="first")
    n = len(df)
    df = df.drop_duplicates("crash_record_id", keep="last")
    q.add("duplicate crash_record_id", "dropped", n - len(df), "latest police notification kept")

    # ---- time
    local_naive = _parse_crash_ts(df["crash_date"].astype("string"))
    q.add("unparseable crash_date", "dropped", local_naive.isna().sum())
    df = df[local_naive.notna()].copy()
    local_naive = local_naive[local_naive.notna()]
    start = pd.Timestamp(cfg["study_period"]["crashes_start"])
    early = local_naive < start
    q.add("crash before citywide reporting", "dropped", early.sum(), f"< {start.date()}")
    now_local = pd.Timestamp(utcnow()).tz_convert(tz).tz_localize(None)
    future = local_naive > now_local
    q.add("crash date in the future", "dropped", future.sum())
    keep = ~(early | future)
    df, local_naive = df[keep].copy(), local_naive[keep]
    local = localize(local_naive, tz, q, "crash times")
    df["crash_ts_local"] = local
    df["crash_ts_utc"] = local.dt.tz_convert("UTC")
    df["hour_utc"] = df["crash_ts_utc"].dt.floor("h")
    df["in_study_period"] = df["crash_ts_utc"] >= study_start_utc(cfg)
    df = df.drop(columns=["crash_date"])
    for col, derived in (("crash_hour", local_naive.dt.hour),
                         ("crash_day_of_week", (local_naive.dt.day_of_week + 1) % 7 + 1),  # 1 = Sunday
                         ("crash_month", local_naive.dt.month)):
        mism = (pd.to_numeric(df[col], errors="coerce") != derived).sum()
        q.add(f"{col} inconsistent with crash_date", "fixed", mism, "recomputed from crash_date")
        df[col] = derived.astype("int8")

    # ---- numeric domains
    sl = pd.to_numeric(df["posted_speed_limit"], errors="coerce")
    bad = sl.notna() & (~sl.between(5, 70) | (sl % 5 != 0))
    q.add("posted_speed_limit outside 5..70 or not a multiple of 5", "nulled", bad.sum(),
          "0 = not recorded; 3, 9, 39, 99 ... = entry errors")
    df["posted_speed_limit"] = sl.mask(bad).astype("Int16")
    if "lane_cnt" in df.columns:
        lc = pd.to_numeric(df["lane_cnt"], errors="coerce")
        bad = (lc.notna() & ~lc.between(1, 12)) | (df["lane_cnt"].notna() & lc.isna())
        q.add("lane_cnt outside 1..12 or non-numeric", "nulled", bad.sum())
        df["lane_cnt"] = lc.mask(bad).astype("Int16")
    nu = pd.to_numeric(df["num_units"], errors="coerce")
    bad = nu.notna() & ~nu.between(1, 50)
    q.add("num_units outside 1..50", "nulled", bad.sum())
    df["num_units"] = nu.mask(bad).astype("Int16")
    inj_cols = ["injuries_total"] + INJURY_COUNTS + [c for c in ("injuries_no_indication", "injuries_unknown")
                                                     if c in df.columns]
    for c in inj_cols:
        v = pd.to_numeric(df[c], errors="coerce")
        neg = v < 0
        if neg.any():
            q.add(f"{c} negative", "nulled", neg.sum())
        df[c] = v.mask(neg).astype("Int16")
    q.add("injury counts missing", "info", df["injuries_total"].isna().sum(), "kept; severity from most_severe_injury")
    parts = df[INJURY_COUNTS].sum(axis=1, min_count=len(INJURY_COUNTS))
    incons = df["injuries_total"].notna() & parts.notna() & (parts != df["injuries_total"])
    df["injuries_inconsistent"] = incons.fillna(False).astype(bool)
    q.add("injuries_total != sum of injury classes", "flagged", incons.sum(), "column injuries_inconsistent")

    # ---- severity labels
    msi = df["most_severe_injury"].astype("string").str.strip().str.upper().fillna("")
    df["any_crash"] = np.int8(1)
    df["injury_crash"] = ((df["injuries_total"].fillna(0) > 0) | msi.isin(INJURY_LEVELS)).astype("int8")
    df["fatal_crash"] = ((df["injuries_fatal"].fillna(0) > 0) | (msi == "FATAL")).astype("int8")
    df["ksi_crash"] = ((df["injuries_fatal"].fillna(0) + df["injuries_incapacitating"].fillna(0) > 0)
                       | msi.isin({"FATAL", "INCAPACITATING INJURY"})).astype("int8")

    # ---- coordinates
    lat = pd.to_numeric(df["latitude"], errors="coerce").astype("float64")
    lon = pd.to_numeric(df["longitude"], errors="coerce").astype("float64")
    bb = cfg["city"]["bbox"]
    null = lat.isna() | lon.isna()
    zero = ~null & ((lat == 0) | (lon == 0))
    outside_bb = ~null & ~zero & ~(lat.between(bb["min_lat"], bb["max_lat"]) & lon.between(bb["min_lon"], bb["max_lon"]))
    q.add("coordinates missing", "flagged", null.sum(), "geo_valid = false")
    q.add("coordinates at (0, 0)", "nulled", zero.sum())
    q.add("coordinates outside city bounding box", "nulled", outside_bb.sum())
    ok = ~(null | zero | outside_bb)
    districts = load_districts(cfg)
    crs = cfg["city"]["projected_crs"]
    pts = gpd.GeoDataFrame({"i": np.flatnonzero(ok.to_numpy())},
                           geometry=gpd.points_from_xy(lon[ok], lat[ok]), crs=4326).to_crs(crs)
    dproj = districts.to_crs(crs)[["district", "geometry"]]
    j = gpd.sjoin(pts, dproj, how="left", predicate="within").drop_duplicates("i")
    district = pd.Series(pd.NA, index=range(len(df)), dtype="Int16")
    district.iloc[j["i"].to_numpy()] = j["district"].astype("Int16").to_numpy()
    # points just outside the polygons (boundary streets): nearest district within the buffer
    miss = j[j["district"].isna()][["i", "geometry"]]
    if len(miss):
        near = gpd.sjoin_nearest(miss, dproj, how="left", max_distance=cfg["city"]["boundary_buffer_m"],
                                 distance_col="dist_m").drop_duplicates("i")
        snapped = near[near["district"].notna()]
        district.iloc[snapped["i"].to_numpy()] = snapped["district"].astype("Int16").to_numpy()
        q.add("coordinates just outside districts (<= buffer)", "fixed", len(snapped),
              f"assigned to nearest district within {cfg['city']['boundary_buffer_m']} m")
        far = near[near["district"].isna()]["i"].to_numpy()
        q.add("coordinates outside the city districts", "nulled", len(far), "e.g. suburbs, O'Hare (district 31)")
        ok.iloc[far] = False
    df["latitude"] = lat.where(ok.to_numpy())
    df["longitude"] = lon.where(ok.to_numpy())
    df["geo_valid"] = ok.to_numpy()
    district = district.where(ok.to_numpy())

    # ---- beat -> district cross-check
    beats = pd.read_parquet(cfg.paths.clean / "beats.parquet", columns=["beat", "district"])
    beat_map = dict(zip(beats["beat"].astype(int), beats["district"].astype(int)))
    beat = pd.to_numeric(df["beat_of_occurrence"], errors="coerce").astype("Int16")
    unknown_beat = beat.notna() & ~beat.isin(list(beat_map))
    q.add("beat_of_occurrence not a current beat", "flagged", unknown_beat.sum(), "beat_district = null")
    df["beat"] = beat
    df["beat_district"] = beat.map(beat_map).astype("Int16")
    agree = district.notna() & df["beat_district"].notna().to_numpy()
    same = (district.to_numpy()[agree.to_numpy()] == df["beat_district"].to_numpy()[agree.to_numpy()])
    rate = float(same.mean()) if len(same) else float("nan")
    q.add("polygon district != beat district", "check", int((~same).sum()), f"agreement {rate:.2%}")
    from_beat = district.isna().to_numpy() & df["beat_district"].notna().to_numpy()
    df["district"] = district.to_numpy()
    df.loc[from_beat, "district"] = df.loc[from_beat, "beat_district"]
    df["district"] = df["district"].astype("Int16")
    df["district_source"] = pd.Categorical(np.select([~district.isna().to_numpy(), from_beat], ["polygon", "beat"], None))
    q.add("district taken from beat (no valid coordinates)", "fixed", from_beat.sum())
    no_d = df["district"].isna()
    q.add("no district (no coordinates and no valid beat)", "flagged", no_d.sum(), "kept for citywide counts")
    df = df.drop(columns=["beat_of_occurrence"])

    # ---- text columns -> categoricals
    for c in df.columns:
        if str(df[c].dtype) in ("string", "large_string[pyarrow]", "string[pyarrow]", "str") and c != "crash_record_id":
            s = df[c].astype("string").str.strip()
            df[c] = s.mask(s == "").astype("category")
    df["crash_record_id"] = df["crash_record_id"].astype("string")
    df = df.sort_values("crash_ts_utc").reset_index(drop=True)

    q.rows_out = len(df)
    q.stats = {
        "first_crash_local": str(df["crash_ts_local"].min()),
        "last_crash_local": str(df["crash_ts_local"].max()),
        "in_study_period": int(df["in_study_period"].sum()),
        "injury_crashes": int(df["injury_crash"].sum()),
        "fatal_crashes": int(df["fatal_crash"].sum()),
        "geo_valid_share": round(float(df["geo_valid"].mean()), 4),
        "district_assigned_share": round(float(df["district"].notna().mean()), 4),
        "beat_polygon_agreement": round(rate, 4),
    }
    write_parquet(df, out / "crashes.parquet")
    return q


# =========================================================================== roads


def _first(v):
    if isinstance(v, list):
        return v[0] if v else None
    if isinstance(v, str) and v.startswith("["):
        try:
            return json.loads(v.replace("'", '"'))[0]
        except Exception:  # noqa: BLE001
            return v
    return v


def _speed_mph(v) -> float:
    v = _first(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).lower().strip()
    try:
        if "mph" in s:
            return float(s.replace("mph", "").strip())
        return round(float(s) / 1.609344, 1)  # OSM default unit is km/h
    except ValueError:
        return np.nan


def clean_roads(cfg: Config, raw: Path, out: Path) -> QualityLog:
    import geopandas as gpd
    import osmnx as ox

    q = QualityLog("roads")
    g = ox.load_graphml(raw / "roads.graphml")
    nodes, edges = ox.graph_to_gdfs(g)
    edges = edges.reset_index()
    q.rows_in = len(edges)
    n = len(edges)
    edges = edges.drop_duplicates(["u", "v", "key"])
    q.add("duplicate edges (u, v, key)", "dropped", n - len(edges))
    zero = edges["length"].fillna(0) <= 0
    q.add("zero-length edges", "dropped", zero.sum())
    edges = edges[~zero]
    loops = edges["u"] == edges["v"]
    q.add("self-loop edges", "info", loops.sum(), "kept (cul-de-sac loops are real roads)")
    edges["highway"] = edges["highway"].map(_first).astype("category")
    edges["name"] = edges.get("name", pd.Series(index=edges.index, dtype=object)).map(_first).astype("string")
    lanes = pd.to_numeric(edges.get("lanes", pd.Series(index=edges.index, dtype=object)).map(_first), errors="coerce")
    bad = lanes.notna() & (~lanes.between(1, 12) | (lanes % 1 != 0))
    q.add("lanes outside 1..12 or fractional", "nulled", bad.sum())
    edges["lanes"] = lanes.mask(bad).astype("Int8")
    sp = edges.get("maxspeed", pd.Series(index=edges.index, dtype=object)).map(_speed_mph)
    bad = sp.notna() & ~sp.between(5, 75)
    q.add("maxspeed outside 5..75 mph", "nulled", bad.sum())
    edges["maxspeed_mph"] = sp.mask(bad).astype("Float32")
    q.add("maxspeed missing (OSM tag absent)", "info", edges["maxspeed_mph"].isna().sum())
    edges["oneway"] = edges["oneway"].astype(bool)
    edges["length_m"] = edges["length"].astype("float32")
    edges["osmid"] = edges["osmid"].map(_first).astype("int64")
    keep = ["u", "v", "key", "osmid", "highway", "name", "lanes", "maxspeed_mph", "oneway", "length_m", "geometry"]
    edges = gpd.GeoDataFrame(edges[keep], geometry="geometry", crs=edges.crs).to_crs(4326)

    districts = load_districts(cfg)
    crs = cfg["city"]["projected_crs"]
    city = districts.to_crs(crs).union_all().buffer(cfg["city"]["boundary_buffer_m"] + 200)
    inside = edges.to_crs(crs).intersects(city)
    q.add("edges outside the city polygon", "dropped", (~inside).sum())
    edges = edges[inside.to_numpy()]
    nodes = nodes.reset_index()[["osmid", "y", "x", "street_count", "geometry"]].to_crs(4326)
    nodes = nodes[nodes["osmid"].isin(set(edges["u"]) | set(edges["v"]))]
    q.rows_out = len(edges)
    q.stats = {"nodes": len(nodes), "edges": len(edges),
               "total_km": round(float(edges["length_m"].sum()) / 1000, 1),
               "km_by_class": (edges.groupby("highway", observed=True)["length_m"].sum() / 1000).round(1)
               .sort_values(ascending=False).head(10).to_dict()}
    write_parquet(edges.reset_index(drop=True), out / "roads_edges.parquet")
    write_parquet(nodes.reset_index(drop=True), out / "roads_nodes.parquet")
    return q


# =========================================================================== traffic

SPEED_MIN, SPEED_MAX = 0, 80  # mph; Tracker speeds <= 0 mean "no estimate", > 80 on arterials are errors


def same_slot_median_fill(df: pd.DataFrame, key: str, value_cols: list[str], tz: str) -> pd.DataFrame:
    """Fill gaps with the median of the same key, local hour-of-day and weekday."""
    local = df["hour_utc"].dt.tz_convert(tz)
    slot = [df[key], local.dt.hour.rename("h"), local.dt.day_of_week.rename("w")]
    for c in value_cols:
        med = df.groupby(slot)[c].transform("median")
        df[c] = df[c].fillna(med)
    return df


def hierarchical_median_fill(df: pd.DataFrame, key: str, col: str, tz: str) -> tuple[pd.DataFrame, dict]:
    """Median fill with fallbacks for slots that never have a valid value:
    (key, local hour, weekday) -> (key, local hour) -> (key).  Returns the frame and the number
    of values filled at each level."""
    local = df["hour_utc"].dt.tz_convert(tz)
    h, w = local.dt.hour.rename("h"), local.dt.day_of_week.rename("w")
    filled = {}
    for label, by in (("same hour + weekday", [df[key], h, w]), ("same hour, any weekday", [df[key], h]),
                      ("region median", [df[key]])):
        before = df[col].isna().sum()
        df[col] = df[col].fillna(df.groupby(by)[col].transform("median"))
        filled[label] = int(before - df[col].isna().sum())
    return df, filled


def fill_short_gaps(s: pd.Series, limit: int, how: str = "interpolate") -> pd.Series:
    """Fill only gaps (runs of NaN) of at most ``limit`` steps that have data on both sides;
    longer gaps stay completely empty (pandas' ``limit`` would fill their first steps)."""
    miss = s.isna()
    run_id = (miss != miss.shift()).cumsum()
    run_len = miss.groupby(run_id).transform("sum")
    filled = s.interpolate(limit_area="inside") if how == "interpolate" else s.ffill()
    inside = s.ffill().notna() & s.bfill().notna()
    return s.where(~(miss & (run_len <= limit) & inside), filled)


def gap_lengths(missing: pd.Series) -> pd.Series:
    """Lengths of consecutive True runs."""
    m = missing.to_numpy()
    if not m.any():
        return pd.Series([], dtype=int)
    runs = np.diff(np.r_[0, m.astype(int), 0])
    return pd.Series(np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1))


def clean_traffic(cfg: Config, raw: Path, out: Path) -> QualityLog:
    import geopandas as gpd
    from shapely.geometry import box

    tz = cfg["city"]["timezone"]
    q = QualityLog("traffic")
    files = sorted(raw.glob("region_*.csv"))
    df = pd.concat([pd.read_csv(f, engine="pyarrow") for f in files if f.stat().st_size > 0], ignore_index=True)
    q.rows_in = len(df)
    q.stats["raw_chunks"] = len(files)
    n = len(df)
    df = df.drop_duplicates()
    q.add("exact duplicate rows", "dropped", n - len(df))
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    q.add("unparseable time / region", "dropped", (df["time"].isna() | df["region_id"].isna()).sum())
    df = df.dropna(subset=["time", "region_id"])
    n = len(df)
    df = df.drop_duplicates(["region_id", "time"], keep="last")
    q.add("duplicate (region, time)", "dropped", n - len(df), "last record kept")
    df["region_id"] = df["region_id"].astype("int16")
    df["ts_utc"] = localize(df["time"], tz, q, "tracker times").dt.tz_convert("UTC")
    nonpos = df["speed"] <= SPEED_MIN
    high = df["speed"] > SPEED_MAX
    q.add("speed <= 0 (no estimate)", "nulled", nonpos.sum())
    q.add(f"speed > {SPEED_MAX} mph (sensor/estimation error)", "nulled", high.sum())
    df["speed"] = df["speed"].mask(nonpos | high)
    for c in ("bus_count", "num_reads"):
        neg = df[c] < 0
        if neg.any():
            q.add(f"{c} negative", "nulled", neg.sum())
        df[c] = df[c].mask(neg)
    df["hour_utc"] = df["ts_utc"].dt.floor("h")
    h = df.groupby(["region_id", "hour_utc"]).agg(
        speed=("speed", "mean"), bus_count=("bus_count", "sum"), num_reads=("num_reads", "sum"),
        n_obs=("speed", "size"), n_valid=("speed", "count")).reset_index()

    # full region x hour grid inside the observed window
    regions = sorted(h["region_id"].unique())
    start = max(h["hour_utc"].min(), study_start_utc(cfg).floor("h"))
    hours = hours_range(start, h["hour_utc"].max())
    grid = pd.MultiIndex.from_product([regions, hours], names=["region_id", "hour_utc"]).to_frame(index=False)
    h = grid.merge(h, on=["region_id", "hour_utc"], how="left")
    h[["n_obs", "n_valid"]] = h[["n_obs", "n_valid"]].fillna(0).astype("int16")
    missing = h["speed"].isna()
    gaps = h.groupby("region_id")["speed"].apply(lambda s: gap_lengths(s.isna()))
    h["was_imputed"] = missing.astype("int8")
    h, stages = hierarchical_median_fill(h, "region_id", "speed", tz)
    q.add("region-hours without a valid speed", "imputed", missing.sum(),
          "region median of: " + ", ".join(f"{k} {v}" for k, v in stages.items()) + "; was_imputed = 1")
    h["bus_count"] = h["bus_count"].fillna(0).astype("int32")
    h["num_reads"] = h["num_reads"].fillna(0).astype("int32")
    h["speed"] = h["speed"].astype("float32")
    left = h["speed"].isna().sum()
    if left:
        q.warn(f"{left} region-hours still without speed after filling")
    q.rows_out = len(h)
    q.stats.update({
        "regions": len(regions), "first_hour_utc": str(hours[0]), "last_hour_utc": str(hours[-1]),
        "observed_share": round(float(1 - missing.mean()), 4),
        "longest_gap_hours": int(gaps.max()) if len(gaps) else 0,
        "gaps_longer_than_24h": int((gaps > 24).sum()) if len(gaps) else 0,
    })
    write_parquet(h, out / "traffic_region_hour.parquet")

    # region boxes
    r = pd.read_csv(raw / "regions.csv")
    r = r.drop_duplicates("region_id")
    geom = [box(w, s, e, n_) for w, s, e, n_ in zip(r["west"], r["south"], r["east"], r["north"])]
    regions_gdf = gpd.GeoDataFrame(r.astype({"region_id": "int16"}), geometry=geom, crs=4326)
    write_parquet(regions_gdf, out / "traffic_regions.parquet")
    q.stats["regions_with_geometry"] = len(regions_gdf)
    return q


# =========================================================================== taxi


def clean_taxi(cfg: Config, raw: Path, out: Path) -> QualityLog:
    tz = cfg["city"]["timezone"]
    q = QualityLog("taxi")
    frames = []
    for side in ("pickup", "dropoff"):
        files = sorted(raw.glob(f"{side}_*.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f, engine="pyarrow") for f in files if f.stat().st_size > 0], ignore_index=True)
        d["side"] = side
        frames.append(d)
        q.stats[f"{side}_chunks"] = len(files)
    df = pd.concat(frames, ignore_index=True)
    q.rows_in = len(df)
    n = len(df)
    df = df.drop_duplicates()
    q.add("exact duplicate rows", "dropped", n - len(df))
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    q.add("unparseable time stamp", "dropped", df["ts"].isna().sum())
    df = df.dropna(subset=["ts"])
    n = len(df)
    df = df.groupby(["side", "area", "ts"], dropna=False, as_index=False)["trips"].sum()
    q.add("duplicate (side, area, 15-min slot) across chunks", "fixed", n - len(df), "summed")
    neg = df["trips"] <= 0
    q.add("non-positive trip count", "dropped", neg.sum())
    df = df[~neg]
    unknown = df["area"].isna()
    bad = ~unknown & ~df["area"].between(1, 77)
    total = df["trips"].sum()
    q.add("trips with unknown community area", "dropped", int(df.loc[unknown, "trips"].sum()),
          f"{df.loc[unknown, 'trips'].sum() / total:.1%} of trips (outside Chicago or masked for privacy)")
    q.add("community area outside 1..77", "dropped", int(df.loc[bad, "trips"].sum()))
    df = df[~(unknown | bad)]
    df["area"] = df["area"].astype("int16")
    df["hour_utc"] = localize(df["ts"], tz, q, "15-min slots").dt.tz_convert("UTC").dt.floor("h")
    h = df.pivot_table(index=["area", "hour_utc"], columns="side", values="trips", aggfunc="sum").reset_index()
    h.columns.name = None
    h = h.rename(columns={"pickup": "pickups", "dropoff": "dropoffs"})

    # full area x hour grid; an hour without trips is a true zero
    start = max(h["hour_utc"].min(), study_start_utc(cfg).floor("h"))
    hours = hours_range(start, h["hour_utc"].max())
    grid = pd.MultiIndex.from_product([range(1, 78), hours], names=["area", "hour_utc"]).to_frame(index=False)
    grid["area"] = grid["area"].astype("int16")
    h = grid.merge(h, on=["area", "hour_utc"], how="left")
    for c in ("pickups", "dropoffs"):
        if c in h.columns:
            h[c] = h[c].fillna(0).astype("int32")
    city = h.groupby("hour_utc")["pickups"].sum()
    dead = city == 0
    q.add("hours with zero trips citywide", "flagged", dead.sum(), "possible feed outage; city_feed_gap = 1")
    h["city_feed_gap"] = h["hour_utc"].map(dead).astype("int8")
    q.rows_out = len(h)
    daily = city.groupby(city.index.tz_convert(tz).date).sum()
    q.stats.update({
        "first_hour_utc": str(hours[0]), "last_hour_utc": str(hours[-1]),
        "total_pickups": int(h["pickups"].sum()),
        "median_daily_pickups": int(daily.median()),
        "days_below_10pct_of_median": int((daily < 0.1 * daily.median()).sum()),
    })
    write_parquet(h, out / "taxi_area_hour.parquet")
    return q


# =========================================================================== weather

WEATHER_RANGES = {
    "temperature_2m": (-45, 50), "relative_humidity_2m": (0, 100), "precipitation": (0, 150),
    "rain": (0, 150), "snowfall": (0, 50), "snow_depth": (0, 5), "wind_speed_10m": (0, 200),
    "wind_gusts_10m": (0, 250), "cloud_cover": (0, 100),
}
WMO_CODES = {0, 1, 2, 3, 45, 48, 51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 71, 73, 75, 77, 80, 81, 82, 85, 86,
             95, 96, 99}


def clean_weather(cfg: Config, raw: Path, out: Path) -> QualityLog:
    q = QualityLog("weather")
    loc = read_json(raw / "locations.json")
    frames = []
    for f in sorted(raw.glob("weather_*.json")):
        payload = json.loads(f.read_text())
        payload = payload if isinstance(payload, list) else [payload]
        if len(payload) != len(loc["district"]):
            raise ValueError(f"{f.name}: {len(payload)} locations, expected {len(loc['district'])}")
        for district, p in zip(loc["district"], payload):
            d = pd.DataFrame(p["hourly"])
            d["district"] = district
            d["grid_lat"], d["grid_lon"] = p["latitude"], p["longitude"]
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    q.rows_in = len(df)
    df["hour_utc"] = pd.to_datetime(df.pop("time"), errors="coerce").dt.tz_localize("UTC")
    q.add("unparseable time", "dropped", df["hour_utc"].isna().sum())
    df = df.dropna(subset=["hour_utc"])
    n = len(df)
    df = df.drop_duplicates(["district", "hour_utc"], keep="last")
    q.add("duplicate (district, hour)", "dropped", n - len(df))
    vars_ = [v for v in cfg.source("weather")["hourly"] if v in df.columns]
    for v, (lo, hi) in WEATHER_RANGES.items():
        if v in df.columns:
            bad = df[v].notna() & ~df[v].between(lo, hi)
            q.add(f"{v} outside [{lo}, {hi}]", "nulled", bad.sum())
            df[v] = df[v].mask(bad)
    if "weather_code" in df.columns:
        bad = df["weather_code"].notna() & ~df["weather_code"].isin(WMO_CODES)
        q.add("weather_code not a WMO code", "nulled", bad.sum())
        df["weather_code"] = df["weather_code"].mask(bad)

    # trailing hours not yet published (ERA5 lag) are null for every variable -> trim
    any_val = df[vars_].notna().any(axis=1)
    last = df.loc[any_val, "hour_utc"].max()
    trimmed = (df["hour_utc"] > last).sum()
    q.add("trailing hours not yet published (ERA5 lag)", "dropped", trimmed)
    df = df[df["hour_utc"] <= last]

    start = max(df["hour_utc"].min(), study_start_utc(cfg).floor("h"))
    hours = hours_range(start, last)
    grid = pd.MultiIndex.from_product([sorted(df["district"].unique()), hours],
                                      names=["district", "hour_utc"]).to_frame(index=False)
    q.add("hours missing from the API response", "info",
          len(grid) - len(df[df["hour_utc"] >= start]))
    df = grid.merge(df[df["hour_utc"] >= start], on=["district", "hour_utc"], how="left")
    df = df.sort_values(["district", "hour_utc"]).reset_index(drop=True)
    limit = cfg.source("weather")["max_interpolate_hours"]
    was_missing = df[vars_].isna()
    cont = [v for v in vars_ if v != "weather_code"]
    df[cont] = df.groupby("district")[cont].transform(lambda s: fill_short_gaps(s, limit, "interpolate"))
    df["weather_code"] = df.groupby("district")["weather_code"].transform(
        lambda s: fill_short_gaps(s, limit, "ffill"))
    imputed = was_missing & df[vars_].notna()
    df["was_imputed"] = imputed.any(axis=1).astype("int8")
    q.add(f"gaps <= {limit} h interpolated", "imputed", int(df["was_imputed"].sum()), "rows with any imputed value")
    still = df[vars_].isna().any(axis=1)
    q.add(f"gaps > {limit} h left missing", "flagged", int(still.sum()))
    df[["grid_lat", "grid_lon"]] = df.groupby("district")[["grid_lat", "grid_lon"]].transform(lambda s: s.ffill().bfill())
    df["district"] = df["district"].astype("int16")
    for v in vars_:
        df[v] = df[v].astype("float32")
    df["weather_code"] = df["weather_code"].astype("Int16")
    q.rows_out = len(df)
    q.stats = {"districts": int(df["district"].nunique()), "first_hour_utc": str(hours[0]),
               "last_hour_utc": str(hours[-1]),
               "distinct_era5_cells": int(df[["grid_lat", "grid_lon"]].drop_duplicates().shape[0])}
    write_parquet(df, out / "weather_district_hour.parquet")
    return q


CLEAN_OUTPUTS = {
    "boundaries": ["districts.parquet", "district_adjacency.parquet", "beats.parquet", "community_areas.parquet"],
    "crashes": ["crashes.parquet"],
    "roads": ["roads_edges.parquet", "roads_nodes.parquet"],
    "traffic": ["traffic_region_hour.parquet", "traffic_regions.parquet"],
    "taxi": ["taxi_area_hour.parquet"],
    "weather": ["weather_district_hour.parquet"],
}


def clean_source(cfg: Config, name: str, raw: Path, out: Path) -> list[QualityLog]:
    LOG.info("cleaning %s from %s", name, raw)
    fn = {"boundaries": clean_boundaries, "crashes": clean_crashes, "roads": clean_roads,
          "traffic": clean_traffic, "taxi": clean_taxi, "weather": clean_weather}[name]
    res = fn(cfg, raw, out)
    return res if isinstance(res, list) else [res]
