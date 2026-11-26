# Dataset layer — sources, acquisition, cleaning and verification

*Intelligent urban accident risk prediction — Chicago reference implementation.*
*Layer 1 of the architecture (“Ingest and clean”), phases P1–P3 of `doc/project_phasing.pdf`.*
*Status: complete, all 45 data checks and all tests passing (build of 2026-11-27).*

---

## 1. Purpose

The model predicts, for each of Chicago's **22 police districts** and each **hour**, the probability
that at least one traffic crash occurs in the next *h* hours. To do this it needs five groups of
open data: the crashes themselves, the district boundaries, the road network, traffic conditions
and weather.

The dataset layer does three things:

1. **Acquisition.** It downloads every source completely from its upstream API into a raw snapshot
   with a manifest (upstream version, fetch time, SHA-256 per file).
2. **Ingestion, verification and cleaning.** It turns each raw snapshot into one clean, typed,
   de-duplicated Parquet table. Every cleaning rule records how many rows it affected, and a set of
   automatic checks must pass before the table is accepted.
3. **Updates and archiving.** It checks upstream for newer versions, rebuilds only what changed,
   zips the replaced version with its date and version number, and deletes archives older than a
   threshold.

Later layers (features, models, API) read **only** the clean tables, never the raw files.

---

## 2. Data sources

| # | Group | Upstream | Access method | Clean coverage | Clean rows |
|---|-------|----------|---------------|----------------|-----------:|
| 1 | **Traffic crashes** | City of Chicago Data Portal, *Traffic Crashes – Crashes* (`85ca-t3if`) | full CSV export (Socrata API) | 2017-09-01 → 2026-11-03 | 1,010,730 |
| 2 | **Police districts, beats, community areas** | Chicago portal `24zt-jpfn`, `n9it-hstw`, `igwz-8jzy` | GeoJSON (Socrata API) | current boundaries | 22 / 274 / 77 |
| 3 | **Road network** | OpenStreetMap through OSMnx (Overpass API) | drivable graph inside the city polygon | snapshot 2026-11-26 | 79,614 edges, 30,463 nodes |
| 4a | **Traffic speed** | Chicago Traffic Tracker – historical congestion by region (`kf7e-cur8`) | SoQL queries, one per month | 2018-03-09 → 2026-04-30 | 29 regions × hours = 2,069,498 |
| 4b | **Traffic demand** | Chicago Taxi Trips 2013–2023 (`wrvz-psew`) and 2024– (`ajtu-isnz`) | SoQL aggregated on the server (pickups per community area and 15 min), weekly windows | 2018-03-01 → 2026-11-01 | 77 areas × hours = 5,852,616 |
| 5 | **Weather** | Open-Meteo Historical Weather API (ERA5 reanalysis) | hourly series at the 22 district centroids, one request per year | 2018-03-01 → 2026-11-21 | 22 districts × hours = 1,683,132 |

**Study period.** Citywide crash reporting starts in September 2017; the Traffic Tracker starts in
March 2018. The common study period therefore starts on **2018-03-01**. Crashes are kept from
2017-09-01 so that history features (lags) are available from the first study hour.

**Why these sources.** Chicago is used as the reference city because all five groups are open,
hourly and long-running. Tehran has no equivalent open data, so every city-specific value is kept
in `config/config.yaml` for a later transfer (see the design document, section 1).

### 2.1 Acquisition details

* **Server-side aggregation.** The taxi table has hundreds of millions of trips. Instead of
  downloading individual trips, the SoQL query groups them on the portal into
  *(community area, 15-minute slot) → trip count*. This cuts the transfer from many gigabytes to
  about 100 MB.
* **Chunked and resumable.** Traffic is fetched in 105 monthly chunks and taxi in 420 weekly chunks.
  Each chunk is written atomically, so an interrupted download resumes with only the missing chunks.
  Requests are retried with exponential back-off.
* **Incremental updates.** On update, chunks older than the last 2 months are reused and only the
  trailing months are downloaded again.
* **Manifest.** Each raw snapshot (`dataset/raw/<source>/manifest.json`) records the upstream version
  stamp (Socrata `rowsUpdatedAt`, the Overpass timestamp or the last ERA5 date), the fetch time and
  the SHA-256 checksum of every file.

---

## 3. Cleaning and verification rules

All times are converted to **UTC** for storage and joins. Local time is America/Chicago, and DST is
handled explicitly: an ambiguous hour is mapped to its first occurrence, and a non-existent hour is
shifted forward. Every rule below is logged with the number of affected rows in
`reports/data_quality/quality_report.md` (and `.json`). The counts shown are from the current build.

### 3.1 Boundaries (districts, beats, community areas)

| Rule | Action | Rows |
|---|---|---:|
| District 31 (airport / unincorporated area, not a patrol district) | dropped | 3 polygons |
| Invalid polygon geometry | repaired (`make_valid`) | 0 |
| Multipart polygons | dissolved by district number | 0 |
| Beats belonging to an excluded district | dropped | 3 |
| Beat district ≠ district polygon containing the beat | checked | 0 |

Result: exactly **22 districts** (599.6 km²) and **274 beats**. A district adjacency table
(**45 pairs** that share a border longer than 50 m) is built for the neighbour features and the
graph models.

### 3.2 Crashes

Rows in: 1,109,972 → rows out: **1,010,730**.

| Rule | Action | Rows |
|---|---|---:|
| Schema check against the reference column list (drift detection) | reported | 0 new / 0 missing |
| Exact duplicate rows; duplicate `crash_record_id` (latest police notification kept) | dropped | 0 |
| Crash before citywide reporting (< 2017-09-01) | dropped | 99,242 |
| Crash date in the future, or unparseable | dropped | 0 |
| DST-ambiguous / non-existent local times | fixed | 210 |
| `crash_hour`, `crash_day_of_week`, `crash_month` inconsistent with `crash_date` | recomputed | 0 |
| Posted speed limit outside 5–70 mph or not a multiple of 5 (entry errors such as 3, 39, 99) | set to null | 5,740 |
| Lane count outside 1–12 | set to null | 4,042 |
| Coordinates missing | flagged `geo_valid = false` | 8,285 |
| Coordinates at (0, 0) | set to null | 66 |
| Coordinates outside the city bounding box or outside all districts | set to null | 0 |
| Coordinates ≤ 100 m outside the district polygons (boundary streets) | assigned to the nearest district | 312 |
| District taken from the beat code when coordinates are missing | fixed | 8,270 |
| Beat code not a current beat | flagged | 84 |
| District from polygon ≠ district from beat code | cross-check | 1,107 (99.89 % agree) |
| No district at all (no coordinates and no valid beat) | kept for citywide counts only | 81 |
| `injuries_total` ≠ sum of injury classes | flagged `injuries_inconsistent` | 0 |

**Severity labels** (used as targets):

* `any_crash` = 1 for every record.
* `injury_crash` = 1 if `injuries_total` > 0, or if the most severe injury is fatal,
  incapacitating or non-incapacitating. There are **154,268** such crashes (15.3 %).
* `fatal_crash` (1,092) and `ksi_crash` (killed or seriously injured) are also kept.

Overall, 99.17 % of crashes have valid coordinates and 99.99 % are assigned to a district.

### 3.3 Road network (OpenStreetMap)

| Rule | Action | Rows |
|---|---|---:|
| Duplicate edges (u, v, key), zero-length edges, edges outside the city | dropped | 0 |
| Self-loops (cul-de-sacs) | kept | 86 |
| Lanes outside 1–12 or fractional | set to null | 1 |
| `maxspeed` outside 5–75 mph | set to null | 0 |
| `maxspeed` tag absent in OSM | informational | 72,622 |

Total length is 10,592 km. By class: residential 6,586 km, secondary 1,725 km, tertiary 1,327 km,
motorway 282 km, primary 259 km.

### 3.4 Traffic speed (Traffic Tracker)

Rows in: 10,776,684 ten-minute records → **2,069,498** region-hours.

| Rule | Action | Rows |
|---|---|---:|
| Exact duplicate rows; duplicate (region, time) | dropped | 0 |
| DST-ambiguous / non-existent tracker times | fixed | 1,276 |
| Speed ≤ 0 (the tracker's code for “no estimate”) | set to null | 896,315 |
| Speed > 80 mph (estimation error) | set to null | 2,570 |
| Aggregation to region-hour: mean speed, total bus count and GPS reads, `n_obs`, `n_valid` | — | — |
| Region-hours with no valid speed | imputed, `was_imputed = 1` | 274,040 (13.2 %) |

**Imputation uses a fallback chain.** First, the median of the same region, local hour and weekday
(261,298 values). If that slot is never observed, the same region and hour on any weekday (6,796).
Failing that, the region's median (5,946). The fallbacks are needed because 30
(region, weekday, hour) slots never have a valid speed upstream, mostly night hours in region 28.

**Upstream gaps.** Three whole months are missing upstream (2023-10, 2024-04, 2024-05), and the
feed has not been updated since 2026-04-30. Both are visible in figure 08.

### 3.5 Traffic demand (taxi pickups)

Rows in: 7,632,549 (area, 15-min slot) counts → **5,852,616** area-hours.

| Rule | Action | Rows |
|---|---|---:|
| Duplicate (area, 15-min slot) across chunks | summed | 0 |
| Trips with unknown community area (outside Chicago or masked for privacy) | dropped | 4,244,483 trips (5.7 %) |
| DST-ambiguous / non-existent slots | fixed | 590 |
| Full 77 areas × hours grid; an hour without trips is a true zero | zero-filled | — |
| Hours with zero trips citywide (feed outage) | flagged `city_feed_gap = 1` | 8 |

There are 69.7 M pickups in total, with a median of 18,176 per day. The 2020 COVID drop is real
and visible in figure 09.

### 3.6 Weather (ERA5)

Rows: **1,683,132** district-hours for 10 variables: temperature, relative humidity,
precipitation, rain, snowfall, snow depth, wind speed, wind gusts, cloud cover and WMO weather code.

| Rule | Action | Rows |
|---|---|---:|
| Duplicate (district, hour); unparseable time | dropped | 0 |
| Values outside physical ranges (e.g. temperature outside −45…50 °C, precipitation < 0) | set to null | 0 |
| Invalid WMO weather code | set to null | 0 |
| Gaps ≤ 3 h | linear interpolation, `was_imputed = 1` | 0 |
| Gaps > 3 h | left missing and flagged | 0 |

The 22 district centroids fall into **10 distinct ERA5 grid cells** (about 0.25° resolution), so
neighbouring districts can share identical weather. This is a property of ERA5, not an error.

---

## 4. Automatic verification (data tests)

After cleaning, every table must pass the checks below before it replaces the current version.
They run through `accident-risk validate` and through `pytest -m data`.

| Source | Check |
|---|---|
| boundaries | exactly 22 districts; district 31 absent; valid WGS84 geometries; centroids inside their polygon; adjacency symmetric and connected; beats unique and mapped; 77 community areas |
| crashes | `crash_record_id` unique; no duplicate events (same time, place, units, injuries; 0.053 % tolerated); timestamps within the reporting window and not in the future; `hour_utc` = floored UTC time; **all valid coordinates inside the bounding box and inside the district polygons (+100 m)**; district ids valid; numeric domains; severity labels consistent; sorted by time |
| roads | edges unique, positive length, valid geometry; inside the city; every edge endpoint exists as a node |
| traffic | unique (region, hour); complete region × hour grid; every speed in (0, 80] mph; counts consistent; imputed share < 50 %; region boxes inside the bounding box |
| taxi | unique (area, hour); complete 77 × hour grid; counts non-negative and non-null |
| weather | unique (district, hour); complete 22 × hour grid; values in physical ranges; missing < 0.1 % |
| all | SHA-256 of each clean file matches `dataset/clean/manifest.json` |

**Current result: 45 / 45 checks pass.** The test suite also contains unit tests of the cleaning
rules on small synthetic inputs (DST handling, gap filling, coordinate rules, schema drift), and
offline tests of the updater and archive manager.

---

## 5. Clean outputs

All files are in `dataset/clean/`. The directory is not tracked in git; it is rebuilt with
`accident-risk build`.

| File | Key | Main columns |
|---|---|---|
| `crashes.parquet` | `crash_record_id` | `crash_ts_local`, `crash_ts_utc`, `hour_utc`, `latitude`, `longitude`, `geo_valid`, `district`, `beat`, `any_crash`, `injury_crash`, `fatal_crash`, `ksi_crash`, and all original attributes (typed and categorical) |
| `districts.parquet` | `district` | `geometry`, `area_km2`, `centroid_lat`, `centroid_lon` |
| `district_adjacency.parquet` | (`district`, `neighbour`) | `shared_border_m` |
| `beats.parquet`, `community_areas.parquet` | `beat` / `area` | `geometry`, `district` / `area_km2` |
| `roads_edges.parquet`, `roads_nodes.parquet` | (`u`, `v`, `key`) / `osmid` | `highway`, `lanes`, `maxspeed_mph`, `oneway`, `length_m`, `geometry` / `street_count` |
| `traffic_region_hour.parquet` | (`region_id`, `hour_utc`) | `speed`, `bus_count`, `num_reads`, `n_obs`, `n_valid`, `was_imputed` |
| `traffic_regions.parquet` | `region_id` | region name, bounding box `geometry` |
| `taxi_area_hour.parquet` | (`area`, `hour_utc`) | `pickups`, `city_feed_gap` |
| `weather_district_hour.parquet` | (`district`, `hour_utc`) | 10 weather variables, `grid_lat`, `grid_lon`, `was_imputed` |
| `manifest.json` | per source | version, upstream version, fetch / clean time, rows and SHA-256 per file |

**Visual report.** `reports/data_report.html` brings together the figures in `reports/figures/`:
time coverage of every source, the district map, crash density map, crashes per month,
hour × weekday and district, missing values, road network, traffic speed with imputed share, taxi
pickups, and weather.

---

## 6. Updates and archive

Crashes are updated upstream every day, so the layer refreshes itself on request:

```
accident-risk update [--source S] [--check-only] [--ignore-period] [--force]
```

1. **Update period.** Each source has its own update period: crashes 1 day, weather 1 day,
   traffic and taxi 7 days, boundaries and roads 30 days. A source whose last check is more
   recent than its period is skipped.
2. **Version check.** The local upstream version is compared with `remote_version()`. Only sources
   that changed upstream are rebuilt. When the boundaries change, the sources that depend on them
   are rebuilt too.
3. **Staging.** The new snapshot is downloaded and cleaned in a staging directory and must pass
   **all** checks of section 4. If any check fails, the update is rejected and the current version
   stays untouched.
4. **Archive.** Before the swap, the current raw and clean files are zipped into
   `dataset/archive/<source>_<YYYYMMDD>_v<N>.zip`, where the date is the snapshot's fetch date and
   `N` is the local version counter.
5. **Retention.** Archives older than `outdated_after_days` (30) are deleted, but the newest archive
   of every source is always kept, and there are at most 10 per source. `accident-risk prune
   --dry-run` shows what would be deleted.
6. **Restore.** `accident-risk restore <zip>` makes an archived version current again. The replaced
   version is archived first.

---

## 7. Known limitations

* **Traffic Tracker ends on 2026-04-30 upstream** and is missing three months (2023-10, 2024-04,
  2024-05). The values there are imputed and flagged. The feature layer must not treat imputed
  speeds as observations.
* **ERA5 resolution.** There are only 10 distinct weather cells for 22 districts, so weather varies
  little between neighbouring districts.
* **Taxi demand is a proxy for traffic volume.** Pickups without a community area (5.7 %) cannot be
  placed, and ride-hailing (TNP) trips are not included.
* **Reporting lag.** Recent crashes can still be added or corrected upstream for some weeks, so the
  last weeks of every snapshot are provisional. The daily update replaces them.
* **Crash under-reporting** (minor crashes not reported to the police) cannot be corrected from the
  data.

---

## 8. Reproducing the layer

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
accident-risk build        # about 1-2 h on the first run (taxi and traffic downloads)
accident-risk validate     # 45 checks
pytest                     # unit, updater and data tests
```
