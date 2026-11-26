"""Phase 4a: spatial alignment of every source to the 22 police districts.

* Traffic Tracker regions -> districts by area-weighted overlap: the district speed is the mean of
  the region speeds weighted by the share of the district (covered part) that each region covers.
* Taxi community areas -> districts by area-weighted overlap: pickups of an area are split over
  the districts in proportion to the share of the area's surface inside each district.
* Road network -> static district statistics: km per road class, road density, intersection density.
* Crashes -> nearest road segment (within ``snap_max_distance_m``), for error analysis and
  road-level risk later. Crashes are already assigned to districts in the clean layer.

All areas and distances are computed in the projected CRS of the city (metres).
Outputs go to ``dataset/features/``.
"""
from __future__ import annotations

import pandas as pd

from .common import LOG, Config
from .quality import QualityLog


def overlap_weights(src, src_key: str, districts, crs: str) -> pd.DataFrame:
    """Intersection areas between source polygons and districts.

    Returns one row per (source unit, district) with
    ``w_src``  share of the source unit's area inside the district (sums to <= 1 per unit) and
    ``w_dst``  share of the district's covered area that comes from the unit (sums to 1 per district).
    """
    import geopandas as gpd

    s = src[[src_key, "geometry"]].to_crs(crs)
    d = districts[["district", "geometry"]].to_crs(crs)
    s["src_area"] = s.area
    inter = gpd.overlay(s, d, how="intersection", keep_geom_type=True)
    inter["inter_km2"] = inter.area / 1e6
    inter = inter[inter["inter_km2"] > 1e-6]
    out = pd.DataFrame({src_key: inter[src_key].to_numpy(), "district": inter["district"].astype("int16").to_numpy(),
                        "inter_km2": inter["inter_km2"].to_numpy()})
    out["w_src"] = out["inter_km2"] * 1e6 / inter["src_area"].to_numpy()
    out["w_dst"] = out["inter_km2"] / out.groupby("district")["inter_km2"].transform("sum")
    return out.sort_values(["district", src_key]).reset_index(drop=True)


def road_stats(edges, nodes, districts, crs: str, classes: dict[str, list[str]]) -> pd.DataFrame:
    """Static road features per district from the OSM graph (edges clipped to district polygons)."""
    import geopandas as gpd

    d = districts[["district", "geometry"]].to_crs(crs)
    d["area_km2"] = d.area / 1e6
    e = edges[["highway", "geometry"]].to_crs(crs)
    e["highway"] = e["highway"].astype(str)
    clipped = gpd.overlay(e, d[["district", "geometry"]], how="intersection", keep_geom_type=True)
    clipped["km"] = clipped.length / 1000
    lookup = {tag: grp for grp, tags in classes.items() for tag in tags}
    clipped["cls"] = clipped["highway"].map(lookup).fillna("other")
    km = clipped.pivot_table(index="district", columns="cls", values="km", aggfunc="sum", fill_value=0.0)
    for grp in [*classes, "other"]:
        if grp not in km:
            km[grp] = 0.0
    km = km[[*classes, "other"]].add_prefix("road_km_")
    out = d[["district", "area_km2"]].set_index("district").join(km).fillna(0.0)
    out["road_km_total"] = out.filter(like="road_km_").sum(axis=1)
    out["road_density_km_per_km2"] = out["road_km_total"] / out["area_km2"]
    major = out[["road_km_motorway", "road_km_primary", "road_km_secondary"]].sum(axis=1)
    out["major_road_share"] = major / out["road_km_total"].where(out["road_km_total"] > 0)

    n = nodes[["street_count", "geometry"]].to_crs(crs)
    n = gpd.sjoin(n[n["street_count"] >= 3], d[["district", "geometry"]], predicate="within")
    inter = n.groupby("district").size()
    out["intersections"] = inter.reindex(out.index).fillna(0).astype("int32")
    out["intersection_density_per_km2"] = out["intersections"] / out["area_km2"]
    out.index = out.index.astype("int16")
    return out.reset_index().astype({c: "float32" for c in out.columns if c not in ("intersections",)})


def snap_crashes(crashes: pd.DataFrame, edges, crs: str, max_dist_m: float) -> pd.DataFrame:
    """Nearest road segment for every crash with valid coordinates."""
    import geopandas as gpd

    c = crashes.loc[crashes["geo_valid"].astype(bool), ["crash_record_id", "longitude", "latitude"]]
    pts = gpd.GeoDataFrame(c[["crash_record_id"]], geometry=gpd.points_from_xy(c["longitude"], c["latitude"]),
                           crs=4326).to_crs(crs)
    e = edges[["u", "v", "key", "highway", "geometry"]].to_crs(crs).reset_index(drop=True)
    j = gpd.sjoin_nearest(pts, e, how="left", max_distance=max_dist_m, distance_col="snap_dist_m")
    j = j[~j.index.duplicated(keep="first")]  # equidistant edges: keep one
    out = pd.DataFrame({
        "crash_record_id": j["crash_record_id"].to_numpy(),
        "u": j["u"].astype("Int64").to_numpy(), "v": j["v"].astype("Int64").to_numpy(),
        "key": j["key"].astype("Int64").to_numpy(),
        "highway": j["highway"].astype(str).where(j["highway"].notna()).to_numpy(),
        "snap_dist_m": j["snap_dist_m"].astype("float32").to_numpy(),
    })
    return out


def build_alignment(cfg: Config, q: QualityLog | None = None) -> dict[str, pd.DataFrame]:
    """Compute and write all alignment tables; returns them."""
    import geopandas as gpd

    from .clean import write_parquet

    q = q or QualityLog("features")
    clean, out = cfg.paths.clean, cfg.paths.features
    crs = cfg["city"]["projected_crs"]
    fcfg = cfg["features"]
    districts = gpd.read_parquet(clean / "districts.parquet")

    regions = gpd.read_parquet(clean / "traffic_regions.parquet")
    tw = overlap_weights(regions, "region_id", districts, crs)
    uncovered = sorted(set(districts["district"]) - set(tw["district"]))
    q.add("districts not covered by any traffic region", "check", len(uncovered), str(uncovered))
    q.stats["traffic_region_district_pairs"] = len(tw)

    areas = gpd.read_parquet(clean / "community_areas.parquet")
    aw = overlap_weights(areas, "area", districts, crs)
    lost = aw.groupby("area")["w_src"].sum()
    q.add("community-area surface outside the 22 districts", "info", int((lost < 0.99).sum()),
          f"areas with < 99 % inside; min share {lost.min():.3f} (pickups there are dropped)")
    q.stats["taxi_area_district_pairs"] = len(aw)

    edges = gpd.read_parquet(clean / "roads_edges.parquet")
    nodes = gpd.read_parquet(clean / "roads_nodes.parquet")
    roads = road_stats(edges, nodes, districts, crs, fcfg["road_classes"])
    q.stats["road_km_in_districts"] = round(float(roads["road_km_total"].sum()), 1)

    crashes = pd.read_parquet(clean / "crashes.parquet", columns=["crash_record_id", "longitude", "latitude",
                                                                 "geo_valid"])
    LOG.info("features: snapping %d crashes to the road network", int(crashes["geo_valid"].sum()))
    snap = snap_crashes(crashes, edges, crs, fcfg["snap_max_distance_m"])
    unmatched = int(snap["u"].isna().sum())
    q.add(f"crashes farther than {fcfg['snap_max_distance_m']} m from any road", "flagged", unmatched,
          "no road segment assigned")
    q.stats["crash_snap_median_m"] = round(float(snap["snap_dist_m"].median()), 1)

    tables = {"traffic_district_weights": tw, "taxi_district_weights": aw, "district_roads": roads,
              "crash_roads": snap}
    for name, df in tables.items():
        write_parquet(df, out / f"{name}.parquet")
    return tables


__all__ = ["overlap_weights", "road_stats", "snap_crashes", "build_alignment"]
