# Data quality report

Generated 2026-11-26T23:49:03+00:00

## features

Rows in: **1,010,730** -> rows out: **1,673,298**

| Rule | Action | Rows | Detail |
|---|---|---:|---|
| districts not covered by any traffic region | check | 0 | [] |
| community-area surface outside the 22 districts | info | 2 | areas with < 99 % inside; min share 0.955 (pickups there are dropped) |
| crashes farther than 100 m from any road | flagged | 4,558 | no road segment assigned |

**Statistics**

- traffic_region_district_pairs: 93
- taxi_area_district_pairs: 154
- road_km_in_districts: 10441.6
- crash_snap_median_m: 10.9
- traffic_available_share: 0.9382
- taxi_available_share: 0.9992
- districts: 22
- hours: 76059
- first_hour_utc: 2018-03-01 06:00:00+00:00
- last_hour_utc: 2026-11-03 08:00:00+00:00
- features: 51
- positive_rate_y_any_h1: 0.3851
- positive_rate_y_any_h3: 0.6996
- positive_rate_y_any_h24: 0.9995
- positive_rate_y_injury_h1: 0.0818
- positive_rate_y_injury_h3: 0.2189
- positive_rate_y_injury_h24: 0.8368
