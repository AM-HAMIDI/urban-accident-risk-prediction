# Tehran accident risk prediction model

## Dataset fields: 
"CRASH_RECORD_ID","CRASH_DATE_EST_I","CRASH_DATE","POSTED_SPEED_LIMIT","TRAFFIC_CONTROL_DEVICE","DEVICE_CONDITION","WEATHER_CONDITION","LIGHTING_CONDITION","FIRST_CRASH_TYPE","TRAFFICWAY_TYPE","LANE_CNT","ALIGNMENT","ROADWAY_SURFACE_COND","ROAD_DEFECT","REPORT_TYPE","CRASH_TYPE","INTERSECTION_RELATED_I","NOT_RIGHT_OF_WAY_I","HIT_AND_RUN_I","DAMAGE","DATE_POLICE_NOTIFIED","PRIM_CONTRIBUTORY_CAUSE","SEC_CONTRIBUTORY_CAUSE","STREET_NO","STREET_DIRECTION","STREET_NAME","BEAT_OF_OCCURRENCE","PHOTOS_TAKEN_I","STATEMENTS_TAKEN_I","DOORING_I","WORK_ZONE_I","WORK_ZONE_TYPE","WORKERS_PRESENT_I","NUM_UNITS","CRASH_MONTH","MOST_SEVERE_INJURY","INJURIES_TOTAL","INJURIES_FATAL","INJURIES_INCAPACITATING","INJURIES_NON_INCAPACITATING","INJURIES_REPORTED_NOT_EVIDENT","INJURIES_NO_INDICATION","INJURIES_UNKNOWN","CRASH_HOUR","CRASH_DAY_OF_WEEK","IDOT_CONTROL_NO","LATITUDE","LONGITUDE","LOCATION"
 
## Dataset layer (Phases 1-3)

Plan: `doc/project_phasing.pdf`. City settings and source IDs: `config/config.yaml`.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
# optional: SOCRATA_APP_TOKEN=... in .env (higher rate limit on data.cityofchicago.org)
```

| source     | upstream                                                   | clean output                                  |
|------------|------------------------------------------------------------|-----------------------------------------------|
| boundaries | Socrata `24zt-jpfn`, `n9it-hstw`, `igwz-8jzy`              | districts, district_adjacency, beats, community_areas |
| crashes    | Socrata `85ca-t3if` (or the local export in `dataset/`)    | crashes.parquet                               |
| roads      | OpenStreetMap via OSMnx (Overpass)                         | roads_edges, roads_nodes                      |
| traffic    | Socrata `kf7e-cur8` (Traffic Tracker, region congestion)   | traffic_region_hour, traffic_regions          |
| taxi       | Socrata `wrvz-psew` (2013-23), `ajtu-isnz` (2024-)         | taxi_area_hour                                |
| weather    | Open-Meteo ERA5 archive API at district centroids          | weather_district_hour                         |

```bash
accident-risk build                 # dataset_provider_pipeline: fetch missing sources, clean, validate, report
accident-risk validate              # run every data check on dataset/clean
accident-risk report                # figures in reports/figures + reports/data_report.html
accident-risk update                # get newer upstream versions of sources whose update period passed
accident-risk update --check-only   # only say which sources have updates
accident-risk update -s crashes --ignore-period
accident-risk status --remote       # local vs upstream versions
accident-risk archives | prune [--dry-run] | restore dataset/archive/<zip>
pytest                              # unit tests + data tests on the cleaned datasets (pytest -m data)
```

Updates are built in a staging folder and only replace the current version when every
validation check passes. The replaced version is zipped to
`dataset/archive/<source>_<YYYYMMDD>_v<N>.zip`. Zips older than `archive.outdated_after_days`
are deleted, but the newest one of each source is always kept.
