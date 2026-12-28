"""Unit tests for the spatial alignment (Phase 4a) on synthetic geometries."""
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from accident_risk.align import overlap_weights, road_stats, snap_crashes

CRS = "EPSG:26916"


def _gdf(df, geoms):
    return gpd.GeoDataFrame(df, geometry=geoms, crs=CRS).to_crs(4326)


@pytest.fixture
def districts():
    # two 1 km x 1 km districts side by side (projected metres)
    return _gdf(pd.DataFrame({"district": np.array([1, 2], dtype="int16")}),
                [box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)])


def test_overlap_weights_split_and_normalise(districts):
    # region 10 covers all of district 1 and half of district 2; region 20 the other half of 2
    src = _gdf(pd.DataFrame({"region_id": [10, 20]}), [box(0, 0, 1500, 1000), box(1500, 0, 2000, 1000)])
    w = overlap_weights(src, "region_id", districts, CRS).set_index(["region_id", "district"])
    assert w.loc[(10, 1), "w_dst"] == pytest.approx(1.0)
    assert w.loc[(10, 2), "w_dst"] == pytest.approx(0.5, abs=1e-3)
    assert w.loc[(20, 2), "w_dst"] == pytest.approx(0.5, abs=1e-3)
    assert w.loc[(10, 1), "w_src"] == pytest.approx(2 / 3, abs=1e-3)
    assert w.groupby("district")["w_dst"].sum().to_numpy() == pytest.approx([1, 1])


def test_overlap_weights_surface_outside_districts_is_lost(districts):
    src = _gdf(pd.DataFrame({"area": [7]}), [box(1500, 0, 2500, 1000)])  # half outside the city
    w = overlap_weights(src, "area", districts, CRS)
    assert w["w_src"].sum() == pytest.approx(0.5, abs=1e-3)


def test_road_stats_clips_edges_and_counts_intersections(districts):
    edges = _gdf(pd.DataFrame({"highway": ["motorway", "residential"]}),
                 [LineString([(500, 500), (1500, 500)]), LineString([(100, 100), (100, 900)])])
    nodes = _gdf(pd.DataFrame({"street_count": [4, 1, 3]}), [Point(500, 500), Point(100, 100), Point(1500, 500)])
    classes = {"motorway": ["motorway"], "primary": ["primary"], "secondary": ["secondary"],
               "tertiary": ["tertiary"], "residential": ["residential"]}
    r = road_stats(edges, nodes, districts, CRS, classes).set_index("district")
    assert r.loc[1, "road_km_motorway"] == pytest.approx(0.5, abs=1e-3)
    assert r.loc[2, "road_km_motorway"] == pytest.approx(0.5, abs=1e-3)
    assert r.loc[1, "road_km_residential"] == pytest.approx(0.8, abs=1e-3)
    assert r.loc[1, "road_km_total"] == pytest.approx(1.3, abs=1e-3)
    assert r.loc[1, "intersections"] == 1 and r.loc[2, "intersections"] == 1  # street_count >= 3 only
    assert r.loc[2, "major_road_share"] == pytest.approx(1.0)


def test_snap_crashes_nearest_within_max_distance():
    edges = gpd.GeoDataFrame({"u": [1, 2], "v": [2, 3], "key": [0, 0], "highway": ["primary", "residential"]},
                             geometry=[LineString([(0, 0), (1000, 0)]), LineString([(0, 500), (1000, 500)])],
                             crs=CRS).to_crs(4326)
    pts = gpd.GeoSeries([Point(200, 20), Point(200, 480), Point(200, 250)], crs=CRS).to_crs(4326)
    crashes = pd.DataFrame({"crash_record_id": ["a", "b", "c"], "longitude": pts.x, "latitude": pts.y,
                            "geo_valid": [True, True, True]})
    s = snap_crashes(crashes, edges, CRS, max_dist_m=100).set_index("crash_record_id")
    assert s.loc["a", "highway"] == "primary" and s.loc["a", "snap_dist_m"] == pytest.approx(20, abs=0.5)
    assert s.loc["b", "highway"] == "residential"
    assert pd.isna(s.loc["c", "u"])  # 250 m from both roads
