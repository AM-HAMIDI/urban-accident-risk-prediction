# Feature layer and test harness

*Intelligent urban accident risk prediction — Chicago reference implementation.*
*Layers 2 (“Align and build features”) and 3 (“Test harness”) of the architecture, phases P4–P5 of
`doc/project_phasing.pdf`. Branch `harness`.*
*Status: complete. 97 tests passed at the end of P5, every feature check passes, and the reference models have been
run through the harness (build of 2026-11-27).*

---

## 1. Scope

The harness is the common test bench that every model goes through: the same rows, the same
chronological split, the same metrics and the same risk levels. It can only test models on the
**district × hour dataset**, and that dataset is built by the feature layer (P4). So the `harness`
branch contains both layers, in this order:

1. **Feature layer (P4).** It aligns the five clean sources to the 22 police districts and builds
   one versioned feature table with targets (`dataset/features/district_hour.parquet`).
2. **Test harness (P5).** It contains the chronological split with rolling-origin folds, the
   adapter interface and registry, the single evaluator, experiment tracking (MLflow) and the
   comparison report. It is validated with three reference models that only count rates.

The real models (logistic regression, XGBoost, LSTM, T-GCN, STGCN) come in P6–P7 and are described in
`doc/layers/models_layer.md`. Each one is just a new adapter.

---

## 2. Feature layer (P4)

### 2.1 Spatial alignment (`src/accident_risk/align.py`)

All areas and distances are computed in UTM 16N (EPSG:26916, metres).

| Source | Method | Result |
|---|---|---|
| Crashes → district | point-in-polygon with beat cross-check (already done in the clean layer) | 99.99 % of crashes assigned |
| Crashes → road segment | nearest OSM edge within 100 m (`sjoin_nearest`) | 997,821 snapped, median distance 10.9 m; 4,558 (0.45 %) farther than 100 m are left unmatched |
| Traffic Tracker regions → districts | area-weighted overlap: district speed = Σ<sub>r</sub> w<sub>rd</sub> · speed<sub>r</sub>, where w<sub>rd</sub> is the share of the district's covered area that lies in region r | 93 region–district pairs; all 22 districts covered |
| Taxi community areas → districts | area-weighted split: pickups<sub>d</sub> = Σ<sub>a</sub> pickups<sub>a</sub> · area(a ∩ d) / area(a) | 154 area–district pairs; 2 areas are partly outside the districts (≥ 95.5 % inside) |
| Road network → districts | edges clipped to the district polygons; km per road class, density, intersections (nodes with ≥ 3 streets) | 10,442 km of road inside the 22 districts |

### 2.2 The district × hour table (`src/accident_risk/features.py`)

* **Grid.** 22 districts × 76,059 hours, from 2018-03-01 00:00 local time to the last crash hour
  (2026-11-03): **1,673,298 rows**. Rows are ordered by (hour, district), so one period reshapes
  directly into the `[T × 22 × F]` tensor that graph models need.
* **Timing convention.** A row is the hour bin that starts at `hour_utc = t`, and the prediction is
  made at the start of that bin. Every feature may use only information available at `t`:

| Group | Features (51 in total) | Time used |
|---|---|---|
| calendar (10) | local hour, weekday, month, weekend, US federal holiday, weekday rush hour (07–10, 16–19), sin/cos of hour and weekday | t |
| history (7) | crashes in bin t−1, t−24, t−168; crashes in the past 24 h; mean per hour over 7 days; injury crashes in the past 24 h and over 7 days | strictly before t |
| neighbours (2) | crashes in the bordering districts (shared border > 50 m) over the past 24 h and 7 days | strictly before t |
| road (11) | area, km of motorway / primary / secondary / tertiary / residential / other, total km, density, major-road share, intersection density | static |
| traffic (5) | district speed in bin t−1, typical speed (profile), speed drop = typical − current, imputed share, availability flag | t−1 |
| taxi (3) | district pickups in bin t−1, pickups over the past 24 h, typical pickups (profile) | t−1 |
| weather (13) | ERA5 temperature, humidity, precipitation, rain, snowfall, snow depth, wind, gusts, cloud cover, WMO code; precipitation of t−2…t; wet flag; imputed flag | t (used as a forecast) |

* **Profiles.** “Typical” speed and pickups are the median per district, local hour and weekday,
  computed only from data up to **2021-12-31** (`features.profile_until`). That is the end of the
  training window of the first rolling fold, so no profile contains validation or test years.
  Imputed traffic hours are excluded from the speed profile.
* **Missing values are kept, not invented.** Traffic is missing where the tracker has no data:
  before 2018-03-09 and after 2026-04-30 (6.2 % of rows, flagged by `traffic_available = 0`).
  Taxi is missing during feed outages and after 2026-11-01 (0.1 %). Models must handle missing
  values, either natively (XGBoost) or with the train-only imputer (section 3.3).

### 2.3 Targets

`y_<target>_h<h>` = 1 if at least one crash (`any`) or injury crash (`injury`) happens in the
district during bins t … t+h−1, i.e. in the next h hours. The value is null when that window
runs past the end of the data. The counts of bin t (`n_any`, `n_injury`) are labels and are never
used as features.

| Target | 1 h | 3 h | 24 h |
|---|---:|---:|---:|
| any crash, positive share | 38.5 % | 70.0 % | **99.95 %** |
| injury crash, positive share | 8.2 % | 21.9 % | 83.7 % |

**Finding: `y_any_h24` is degenerate.** At district level, Chicago has at least one crash in
almost every 24-hour window, so this target carries no usable signal. `y_injury_h24` is also very
imbalanced in the other direction. The informative targets are **any crash at 1 h and 3 h** and
**injury crash at 1 h and 3 h**. Section 6 lists the options for the 24 h horizon; the decision
belongs to model selection (P8).

### 2.4 Feature checks and leakage tests

`accident-risk features` rebuilds the table and runs these checks (all pass):

* unique (district, hour), complete 22 × hour grid, ordered by (hour, district);
* calendar, history, neighbour, road and weather features complete;
* no label or target among the features;
* `crash_lag1` equals the previous hour's count in every district;
* `y_any_h1` = (crash in the current bin); a longer horizon is never lower than a shorter one;
  an injury target implies the any-crash target;
* a target is null only in its last h−1 hours.

Unit tests (`test/test_features.py`) check every feature against its definition on a synthetic
city. The **leakage test** changes crashes and traffic after a time T and asserts that **no
feature** of any row at or before T changes, while the targets just before T do change. A second
test asserts that the profiles ignore data after `profile_until`.

---

## 3. Test harness (P5), `src/accident_risk/harness/`

### 3.1 Chronological split (`split.py`)

| Period | Local dates | Rows (h = 1) |
|---|---|---:|
| train | 2018-03-01 – 2023-12-31 | 1,125,696 |
| validation | 2024-01-01 – 2024-12-31 | 193,248 |
| test | 2025-01-01 – 2025-12-31 | 192,720 |

**Purge.** A row belongs to a period only if its whole target window [t, t+h) lies inside the
period. This leaves a gap of h hours between periods, so no training label looks into validation
and no validation label looks into test. For h = 24, 23 hours × 22 districts are removed at each
boundary. Periods are local calendar dates and are converted to UTC with DST handled correctly.

**Rolling-origin folds.** There are three folds with an expanding training window and one
validation year each: train → 2021 / validate 2022, train → 2022 / validate 2023, and
train → 2023 / validate 2024. They show whether a model is stable across years. Data from 2026 is
not used by the harness; it stays for live checks of the API.

### 3.2 Adapter interface and registry (`adapters.py`)

Every model is connected through a thin adapter:

```python
@register
class MyModel(ModelAdapter):
    name = "my_model"
    def fit(self, X, y, X_val=None, y_val=None): ...   # X: meta + calendar + self.features
        return self
    def predict_proba(self, X): ...                    # P(crash in the next h hours), shape (n,)
```

* `X` is the feature frame in (hour, district) order, and `y` is a 0/1 array.
  Validation data is passed to `fit` only for early stopping; the harness never trains on it.
* Anything fitted on data, such as scalers, imputers or encoders, must be fitted inside `fit` on
  training rows only. `TrainOnlyPreprocessor` does median imputation and standardisation that way;
  a test proves the statistics come from the training rows.
* `make_adapter(name, features, **params)` builds a model from the registry, and
  `accident-risk harness models` lists them.

### 3.3 Reference models

These three models only count rates. They set the floor that every learned model must beat.

| Model | Prediction |
|---|---|
| `prior` | the constant training base rate, i.e. no information |
| `district_rate` | the training rate of the district |
| `historical_rate` | the training rate of (district, weekday, local hour), shrunk towards the district rate: (positives + m · district rate) / (n + m), with m = 20 |

### 3.4 The single evaluator (`evaluate.py`)

| Output | Definition |
|---|---|
| **PR-AUC** (primary) | average precision on the test year; *lift* = PR-AUC / base rate, where 1.0 means no skill |
| ROC-AUC, Brier, log loss | ranking quality and calibration |
| Precision, Recall, F1 | at one threshold: the threshold that maximises F1 on **validation**, applied unchanged to test |
| Risk levels | cuts at the validation quantiles so that the top 10 % of validation district-hours are Critical, the next 20 % High and the next 30 % Medium (the rest Low). The cuts are then **frozen** and applied to test. Each level is reported as rows, crashes, observed crash rate, lift and share of all crashes captured. Tied predictions stay in the lower level, so a constant model gives “all Low”, never “all Critical”. |
| Error analysis | the same metrics per district, local hour, weekday / weekend and wet / dry weather |
| Stability | PR-AUC mean ± std over the three rolling folds |
| Cost | fit time and prediction time per 1,000 rows (the tie-breaker in P8) |

### 3.5 Tracking and reports (`tracking.py`, `runner.py`, `report.py`)

* `run_experiment` performs one complete run: load features → split and purge → fit → predict
  validation and test → evaluate → log. It can also drop one feature group at a time
  (`drop_groups`), which is ready for the ablation in P8.
* **Local run directory.** Every run writes `reports/harness/runs/<run_id>/` with the params,
  summary, risk-level tables, error breakdown, PR curve and folds. These files are readable
  without any server.
* **MLflow.** The same params, metrics and files are logged to MLflow, with a SQLite store in
  `mlruns/`. Browse them with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
  If MLflow is unavailable, logging falls back to the local run directory only.
* **Comparison report.** `accident-risk harness report` writes `reports/harness/comparison.md`
  and `comparison.csv` (the latest run per model, target and horizon). For each target and
  horizon it also draws the test PR curves of all models, the crash rate per frozen risk level,
  and the PR-AUC per district.

### 3.6 Added in P6–P7

* **Hooks for deep models.** An adapter with `lookback > 0` gets the feature rows just before each period
  (`set_history`, no labels). An adapter with `needs_graph` gets the district adjacency (`set_graph`).
  `tables` lets a model log extra tables, such as SHAP importance.
* **Reliability.** Every run writes `calibration_test.csv`: mean prediction against observed crash rate in
  ten bins. The report draws one figure per target and horizon.
* **Significance.** `accident-risk harness compare -r xgboost` compares every model with a reference model on
  the test year. It draws whole weeks with replacement, scores both models on the same weeks, and gives a
  95 % interval for the PR-AUC difference. It needs `predictions_test.parquet` of both runs, which is not in
  git, so the runs must be made on the same machine.
* **Parameters** can be set per model in `config.yaml: harness.model_params`.

These parts are tested on synthetic data. The reference runs below are older and have no reliability table.

---

## 4. Reference results (test year 2025)

| Target | Base rate | `prior` | `district_rate` | `historical_rate` | `historical_rate` folds |
|---|---:|---:|---:|---:|---:|
| any crash, 1 h | 0.383 | 0.383 | 0.471 | **0.616** | 0.615 ± 0.007 |
| any crash, 3 h | 0.696 | 0.696 | 0.773 | **0.892** | 0.893 ± 0.003 |
| injury crash, 1 h | 0.087 | 0.087 | 0.113 | **0.151** | 0.144 ± 0.012 |
| injury crash, 3 h | 0.230 | 0.230 | 0.292 | **0.373** | 0.359 ± 0.021 |
| any crash, 24 h | 0.9998 | 0.9998 | 1.000 | 1.000 | degenerate target |

The table shows test PR-AUC. Full metrics are in `reports/harness/comparison.md`.

**Reading the results:**

* `prior` scores exactly the base rate, which confirms that the evaluator has no bias.
* The spatial and temporal pattern alone, captured by `historical_rate`, already gives a
  **lift of 1.6–1.75** at 1 h. For any crash at 1 h, the frozen Critical level (10 % of
  district-hours) has an observed crash rate of 72 % against 38 % on average (lift 1.88), and
  Low has 19 %.
* The fold scores are close to the test scores, so these rates are stable from year to year.
* **This is the floor for P6–P8.** A learned model has to beat `historical_rate`; it does not
  need to beat `prior`.

---

## 5. Tests

| File | What it proves |
|---|---|
| `test/test_align.py` | overlap weights (split, normalisation, lost surface), road clipping and intersections, crash snapping within the maximum distance |
| `test/test_features.py` | lag / past-window / future-window semantics, values against definitions, **no leakage from the future**, profiles limited to `profile_until`, checks on the real table |
| `test/test_harness_split.py` | periods disjoint, target window inside the period, h-hour gap, local midnight boundaries, overlapping periods rejected, configured splits valid |
| `test/test_harness_adapters.py` | registry, adapter contract, historical rate learns the structure and falls back, preprocessor uses training statistics only |
| `test/test_harness_evaluate.py` | metrics against definitions and scikit-learn, optimal F1 threshold, risk-level shares, constant model → Low, level table, breakdowns, frozen threshold and cuts, PR points |
| `test/test_harness_runner.py` | end-to-end run on a synthetic table: run directory complete, threshold taken from validation, folds, feature-group drop, MLflow logging, comparison report |

The suite had **97 tests** at the end of P5. The tests added since are listed in
`doc/layers/models_layer.md`.

---

## 6. Open points for the next phases

* **24 h horizon.** `y_any_h24` is almost always 1 at district level. Options: drop the
  any-crash 24 h target; replace it with a count threshold (e.g. “more crashes than the
  district's 75th percentile”); or predict at beat level. This is a design decision for P8.
* **Weather is used as a perfect forecast.** Training uses the ERA5 reanalysis of hour t. In
  serving (P9) the value must come from a weather forecast API, so offline scores are slightly
  optimistic. A forecast-noise ablation can quantify this.
* **Traffic after 2026-04-30** is missing upstream. It doesn't affect train, validation or test
  (2018–2025), but live predictions need `traffic_available = 0` handling or a replacement source.
* **Reference repository checks** (T-GCN, STGCN, GSNet on their own data): see
  `doc/layers/models_layer.md`, section 5.

## 7. Reproducing

```bash
accident-risk features                       # alignment + feature table + checks (≈ 1 min)
accident-risk harness models                 # registered adapters
accident-risk harness run -m prior -m district_rate -m historical_rate \
    -t any -t injury -H 1 -H 3 -H 24 --folds  # ≈ 45 s
accident-risk harness report                 # reports/harness/comparison.md + figures
pytest
```
