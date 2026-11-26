# Data quality report

Generated 2026-11-26T23:24:25+00:00

## districts

Rows in: **25** -> rows out: **22**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| district number not numeric | dropped | 0 |  |
| excluded district (31: airport/unincorporated) | dropped | 3 | excluded=[31] |
| invalid polygon geometry | fixed | 0 | shapely make_valid |
| multipart district polygons | fixed | 0 | dissolved by district number |
| adjacency pairs (shared border > 50 m) | info | 45 |  |

**Statistics**

- districts: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 22, 24, 25]
- total_area_km2: 599.6

## beats

Rows in: **277** -> rows out: **274**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| beat/district not numeric | dropped | 0 |  |
| beats in excluded districts | dropped | 3 |  |
| invalid polygon geometry | fixed | 0 |  |
| duplicate / multipart beats | fixed | 0 | dissolved by beat number |
| beat district != containing district polygon | check | 0 |  |

## community_areas

Rows in: **77** -> rows out: **77**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| area number not numeric | dropped | 0 |  |
| invalid polygon geometry | fixed | 0 |  |

## crashes

Rows in: **1,109,972** -> rows out: **1,010,730**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| schema drift: new upstream columns | info | 0 |  |
| schema drift: missing reference columns | info | 0 |  |
| exact duplicate rows | dropped | 0 |  |
| missing crash_record_id | dropped | 0 |  |
| duplicate crash_record_id | dropped | 0 | latest police notification kept |
| unparseable crash_date | dropped | 0 |  |
| crash before citywide reporting | dropped | 99,242 | < 2017-09-01 |
| crash date in the future | dropped | 0 |  |
| DST-ambiguous/nonexistent crash times | fixed | 210 | ambiguous -> first occurrence, nonexistent -> shifted forward |
| crash_hour inconsistent with crash_date | fixed | 0 | recomputed from crash_date |
| crash_day_of_week inconsistent with crash_date | fixed | 0 | recomputed from crash_date |
| crash_month inconsistent with crash_date | fixed | 0 | recomputed from crash_date |
| posted_speed_limit outside 5..70 or not a multiple of 5 | nulled | 5,740 | 0 = not recorded; 3, 9, 39, 99 ... = entry errors |
| lane_cnt outside 1..12 or non-numeric | nulled | 4,042 |  |
| num_units outside 1..50 | nulled | 0 |  |
| injury counts missing | info | 2,247 | kept; severity from most_severe_injury |
| injuries_total != sum of injury classes | flagged | 0 | column injuries_inconsistent |
| coordinates missing | flagged | 8,285 | geo_valid = false |
| coordinates at (0, 0) | nulled | 66 |  |
| coordinates outside city bounding box | nulled | 0 |  |
| coordinates just outside districts (<= buffer) | fixed | 312 | assigned to nearest district within 100 m |
| coordinates outside the city districts | nulled | 0 | e.g. suburbs, O'Hare (district 31) |
| beat_of_occurrence not a current beat | flagged | 84 | beat_district = null |
| polygon district != beat district | check | 1,107 | agreement 99.89% |
| district taken from beat (no valid coordinates) | fixed | 8,270 |  |
| no district (no coordinates and no valid beat) | flagged | 81 | kept for citywide counts |

**Statistics**

- first_crash_local: 2017-09-01 00:01:00-05:00
- last_crash_local: 2026-11-03 02:12:00-06:00
- in_study_period: 953785
- injury_crashes: 154268
- fatal_crashes: 1092
- geo_valid_share: 0.9917
- district_assigned_share: 0.9999
- beat_polygon_agreement: 0.9989

## weather

Rows in: **1,683,264** -> rows out: **1,683,132**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| unparseable time | dropped | 0 |  |
| duplicate (district, hour) | dropped | 0 |  |
| temperature_2m outside [-45, 50] | nulled | 0 |  |
| relative_humidity_2m outside [0, 100] | nulled | 0 |  |
| precipitation outside [0, 150] | nulled | 0 |  |
| rain outside [0, 150] | nulled | 0 |  |
| snowfall outside [0, 50] | nulled | 0 |  |
| snow_depth outside [0, 5] | nulled | 0 |  |
| wind_speed_10m outside [0, 200] | nulled | 0 |  |
| wind_gusts_10m outside [0, 250] | nulled | 0 |  |
| cloud_cover outside [0, 100] | nulled | 0 |  |
| weather_code not a WMO code | nulled | 0 |  |
| trailing hours not yet published (ERA5 lag) | dropped | 0 |  |
| hours missing from the API response | info | 0 |  |
| gaps <= 3 h interpolated | imputed | 0 | rows with any imputed value |
| gaps > 3 h left missing | flagged | 0 |  |

**Statistics**

- districts: 22
- first_hour_utc: 2018-03-01 06:00:00+00:00
- last_hour_utc: 2026-11-21 23:00:00+00:00
- distinct_era5_cells: 10

## roads

Rows in: **79,614** -> rows out: **79,614**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| duplicate edges (u, v, key) | dropped | 0 |  |
| zero-length edges | dropped | 0 |  |
| self-loop edges | info | 86 | kept (cul-de-sac loops are real roads) |
| lanes outside 1..12 or fractional | nulled | 1 |  |
| maxspeed outside 5..75 mph | nulled | 0 |  |
| maxspeed missing (OSM tag absent) | info | 72,622 |  |
| edges outside the city polygon | dropped | 0 |  |

**Statistics**

- nodes: 30463
- edges: 79614
- total_km: 10592.5
- km_by_class: {'residential': 6585.60009765625, 'secondary': 1725.199951171875, 'tertiary': 1327.300048828125, 'motorway': 281.70001220703125, 'primary': 258.8999938964844, 'motorway_link': 183.8000030517578, 'unclassified': 155.0, 'trunk': 31.700000762939453, 'busway': 9.300000190734863, 'secondary_link': 9.100000381469727}

## traffic

Rows in: **10,776,684** -> rows out: **2,069,498**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| exact duplicate rows | dropped | 0 |  |
| unparseable time / region | dropped | 0 |  |
| duplicate (region, time) | dropped | 0 | last record kept |
| DST-ambiguous/nonexistent tracker times | fixed | 1,276 | ambiguous -> first occurrence, nonexistent -> shifted forward |
| speed <= 0 (no estimate) | nulled | 896,315 |  |
| speed > 80 mph (sensor/estimation error) | nulled | 2,570 |  |
| region-hours without a valid speed | imputed | 274,040 | region median of: same hour + weekday 261298, same hour, any weekday 6796, region median 5946; was_imputed = 1 |

**Statistics**

- raw_chunks: 105
- regions: 29
- first_hour_utc: 2018-03-09 21:00:00+00:00
- last_hour_utc: 2026-04-30 06:00:00+00:00
- observed_share: 0.8676
- longest_gap_hours: 2392
- gaps_longer_than_24h: 613
- regions_with_geometry: 29

## taxi

Rows in: **7,632,549** -> rows out: **5,852,616**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| exact duplicate rows | dropped | 0 |  |
| unparseable time stamp | dropped | 0 |  |
| duplicate (side, area, 15-min slot) across chunks | fixed | 0 | summed |
| non-positive trip count | dropped | 0 |  |
| trips with unknown community area | dropped | 4,244,483 | 5.7% of trips (outside Chicago or masked for privacy) |
| community area outside 1..77 | dropped | 0 |  |
| DST-ambiguous/nonexistent 15-min slots | fixed | 590 | ambiguous -> first occurrence, nonexistent -> shifted forward |
| hours with zero trips citywide | flagged | 8 | possible feed outage; city_feed_gap = 1 |

**Statistics**

- pickup_chunks: 420
- first_hour_utc: 2018-03-01 06:00:00+00:00
- last_hour_utc: 2026-11-01 05:00:00+00:00
- total_pickups: 69708432
- median_daily_pickups: 18176
- days_below_10pct_of_median: 30
