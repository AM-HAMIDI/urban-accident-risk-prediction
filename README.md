# Intelligent urban accident risk prediction

This system predicts, for every police district and every hour, the **probability of a traffic
crash in the next 1, 3 or 24 hours**. The probability is the risk score. It is mapped to four risk
levels (Low, Medium, High, Critical), served through a REST API and shown on a district map.

**Chicago** is the reference city because all the data needed is open, hourly and long-running.
Every city-specific value lives in `config/config.yaml`, so the pipeline can later be moved to
**Tehran**.

## Architecture

```
 Crashes   22 districts   Road network   Traffic (tracker + taxi)   Weather (ERA5)
    \           |              |                  |                      /
     ------------------------------------------------------------------
  1  Ingest and clean     duplicates, invalid coordinates, time zones, severity, gap filling
  2  Align and features   district join, road matching, district x hour grid, lags, neighbours
     Dataset              one row per district-hour, versioned Parquet, chronological split
  3  Test harness         adapters (LR, XGBoost, LSTM, T-GCN, STGCN) + one evaluator, MLflow
  4  Model selection      best test PR-AUC; the simpler model wins if the gap is < 0.02
     FastAPI REST API  <-- HTTP/JSON -->  Streamlit dashboard (22-district map, ranking, trends)
```

The full design is in `doc/accident_risk_design.pdf`, and the build order (one branch and one
review gate per phase) is in `doc/project_phasing.pdf`.

## Status

| Phase | Layer | Status | Documentation |
|---|---|---|---|
| P0–P3 | Data: acquire 5 sources, clean, verify, update and archive | **done** (merged into `main`) | [`doc/layers/dataset_layer.md`](doc/layers/dataset_layer.md) |
| P4 | Align and build features: 22 × hour table, 51 features, 6 targets | **done** (`harness` branch) | [`doc/layers/harness_layer.md`](doc/layers/harness_layer.md) |
| P5 | Test harness: split + folds, adapters, single evaluator, MLflow, reference models | **done** (`harness` branch) | [`doc/layers/harness_layer.md`](doc/layers/harness_layer.md) |
| P6–P7 | Baselines and advanced models: LR, XGBoost, LSTM, T-GCN, STGCN | **done** (`models-deep` branch), [results](doc/P6_P7_RESULTS.md): no deep model beats XGBoost by 0.02 PR-AUC | [`doc/layers/models_layer.md`](doc/layers/models_layer.md) |
| P8 | Model selection: XGBoost chosen, trained and stored for 4 tasks | **done** (`selection` branch): [comparison](doc/model_comparison.pdf), [models explained](doc/models_explained.pdf) | [`doc/layers/selection_layer.md`](doc/layers/selection_layer.md) |
| P9 | REST API | **done** (`api` branch) | [`doc/layers/api_layer.md`](doc/layers/api_layer.md) |
| P10 | Dashboard | **done** (`dashboard` branch) | [`doc/layers/dashboard_layer.md`](doc/layers/dashboard_layer.md) |
| P11–P12 | Packaging, Tehran transfer | planned | — |

Open items for every layer, and the final verification checklist, are in
[`doc/REMAINING.md`](doc/REMAINING.md).

## Repository layout

```
config/config.yaml        city, study period, source IDs, update periods, archive retention
src/accident_risk/        Python package
  sources.py              Phase 1: downloaders (Socrata, OSMnx, Open-Meteo), resumable + versioned
  clean.py                Phase 2: cleaning rules per source, quality log
  validate.py             Phase 2: data checks (duplicates, coordinates, grids, domains, checksums)
  pipeline.py             dataset_provider_pipeline, updater, archive / prune / restore
  align.py                Phase 4: sources -> districts (area-weighted), road stats, crash -> road
  features.py             Phase 4: district x hour feature table, targets, feature checks
  harness/                Phase 5: split, adapters, evaluate, tracking, runner, report
  models/                 Phases 6-7: one directory per model (upstream source + adapter), benchmarks
  api/                    Phase 9: FastAPI endpoints, live features, weather forecast
  dashboard/              Phase 10: Streamlit page on top of the API
  selection.py            Phase 8: selection rule, final training, ablation, missing sources, cost
  visualize.py, quality.py  figures, HTML and Markdown reports
  cli.py                  `accident-risk` command line
test/                     unit tests, updater tests, data tests on dataset/clean
dataset/                  raw/, clean/, archive/ (git-ignored, rebuilt by the CLI)
trained_models/           the selected models: weights + card.json, loaded by the API
reports/                  data quality report, figures, data_report.html, harness/, selection/
mlruns/                   MLflow tracking store (git-ignored)
doc/                      design, phasing plan, layer documents, remaining work
```

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
# optional: put SOCRATA_APP_TOKEN=... in .env for a higher rate limit on data.cityofchicago.org
```

## Data layer

| Source | Upstream | Clean output |
|---|---|---|
| boundaries | Socrata `24zt-jpfn`, `n9it-hstw`, `igwz-8jzy` | districts, district_adjacency, beats, community_areas |
| crashes | Socrata `85ca-t3if` (or a local export placed in `dataset/`) | crashes |
| roads | OpenStreetMap via OSMnx (Overpass) | roads_edges, roads_nodes |
| traffic | Socrata `kf7e-cur8` (Traffic Tracker, congestion by region) | traffic_region_hour, traffic_regions |
| taxi | Socrata `wrvz-psew` (2013–23), `ajtu-isnz` (2024–) | taxi_area_hour |
| weather | Open-Meteo ERA5 archive API at the district centroids | weather_district_hour |

```bash
accident-risk build                 # dataset_provider_pipeline: fetch missing sources, clean, validate, report
accident-risk validate              # run every data check on dataset/clean
accident-risk report                # figures in reports/figures + reports/data_report.html
accident-risk update                # rebuild sources that changed upstream and whose update period has passed
accident-risk update --check-only   # only report which sources have updates
accident-risk update -s crashes --ignore-period
accident-risk status --remote       # local vs. upstream versions
accident-risk archives | prune [--dry-run] | restore dataset/archive/<zip>
```

Updates are built in a staging directory and replace the current version only when every
validation check passes. The replaced version is zipped to
`dataset/archive/<source>_<YYYYMMDD>_v<N>.zip`. Archives older than `archive.outdated_after_days`
are deleted, but the newest archive of each source is always kept.

Details of every source, cleaning rule (with affected row counts), check and limitation are in
[`doc/layers/dataset_layer.md`](doc/layers/dataset_layer.md).

## Features and test harness

```bash
accident-risk features                   # align sources to districts, build dataset/features/district_hour.parquet, check it
accident-risk harness models             # registered model adapters
accident-risk harness run -m historical_rate -t any -t injury -H 1 -H 3 --folds
accident-risk harness tune -t any -H 1   # Optuna search for XGBoost on the validation year
accident-risk harness compare -r xgboost # is the PR-AUC gap to XGBoost larger than the noise?
accident-risk harness report             # reports/harness/comparison.md + PR curves, risk levels, per-district PR-AUC
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse the tracked runs
```

A new model is one directory in `src/accident_risk/models/`, copied from `_template/`, with one adapter
class (`fit`, `predict_proba`). The harness gives every model the same rows, split,
threshold rule, frozen risk levels and metrics. Details and the reference results are in
[`doc/layers/harness_layer.md`](doc/layers/harness_layer.md).

## Models

```bash
accident-risk models verify              # upstream files are byte-identical to their pinned commits
accident-risk models fetch               # GSNet code and the papers' own data (not in git)
accident-risk models benchmark -m tgcn   # train a paper's model on the paper's data
```

Sources, licences, adapters and reproduction results are in
[`doc/layers/models_layer.md`](doc/layers/models_layer.md).

## Selected model

XGBoost is used for every task: no deep model beats it by the required 0.02 PR-AUC. The trained models are in
`trained_models/`.

| Directory | Use |
|---|---|
| `xgboost_<target>_h<h>` | evaluation and past data: every feature on time |
| `xgboost_<target>_h<h>_live` | live use (API): only features that are known in time, because crash reports, taxi trips and traffic speeds arrive late or not at all |

```python
from accident_risk.features import live_features
from accident_risk.harness.store import load_model
load_model("trained_models/xgboost_any_h1").predict(rows)     # p, level, alert per district and hour
load_model("trained_models/xgboost_any_h1_live").predict(live_features(rows, delay_hours=72))
```

`accident-risk select train` and `accident-risk select train --live` train and store them again. All commands are in
[`doc/layers/selection_layer.md`](doc/layers/selection_layer.md).

## REST API and dashboard

```bash
accident-risk serve        # http://127.0.0.1:8000/docs
accident-risk dashboard    # second terminal: http://127.0.0.1:8501
```

Risk for any hour from March 2018 to three days ahead: one district, all districts as a map or ranking, or a trend.

## Tests

```bash
pytest              # everything
pytest -m data      # only the checks on the cleaned datasets (skipped when not built)
```
