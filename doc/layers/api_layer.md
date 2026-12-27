# REST API

*Phase P9. Branch `api`. Status: complete, waiting for the owner's review.*

```bash
accident-risk serve            # http://127.0.0.1:8000, interactive documentation under /docs
accident-risk api-check        # the two measurements of section 4
```

## 1. Endpoints

| Endpoint | Answer |
|---|---|
| `POST /predict` | risk score, level, main reasons and inputs of one district |
| `GET /risk-map` | all 22 districts as GeoJSON |
| `GET /ranking` | districts from highest to lowest risk; `limit` |
| `GET /district/{id}/trend` | hour by hour before and after a time, with observed crashes where known; `hours_back`, `hours_ahead` |
| `GET /health` | models, age of the data, range of times that can be asked |

Common inputs: a time (`start_time` in `/predict`, `time` elsewhere), `horizon` (1 or 3 hours), `target` (`any` or
`injury`). A time without offset is Chicago time. It is rounded down to the full hour. Without a time, the current hour is used.

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
     -d '{"district": 8, "start_time": "2026-12-29T16:00", "horizon": 1, "target": "any"}'
```

* `risk_score` is the probability of at least one crash in the period.
* `level` uses the limits frozen in the validation year. Critical means: among the top 10 % of all district-hours.
* `reasons` are SHAP values in log-odds, added up per topic (for example all rain features together).
* The 24-hour horizon of the design is not offered: a crash happens somewhere in a district within a day in 99.95 % of cases.

| Code | Meaning |
|---|---|
| 404 | no such district |
| 422 | a value is not allowed, or the time is outside the range in `/health` |
| 503 | the data for this hour are missing (no forecast, or crash data too old) |

## 2. How an answer is made

1. **Models:** the four `*_live` models from `trained_models/`, loaded at start-up with a hash check.
2. **Crash counts:** `dataset/clean/crashes.parquet`. The file is read again when an update replaces it.
3. **Weather:** the ERA5 archive for past hours, the Open-Meteo forecast after its end. The forecast is renewed every hour in the
   background, so a request does not wait for it.
4. **Features:** `build_feature_frame` and `live_features`, the same code that built the training table. For past hours the rows are
   identical to those of training (tested on three days, all 40 features, no difference).
5. Results are kept per day until the crash data or the forecast change.

Past hours are also scored with the live models: the answer is what the system would have said then, but with the
observed weather. Hours up to 2023 are part of the training data, so scores there look better than they are.

## 3. Limits (`config.yaml: api`)

| Setting | Value | Reason |
|---|---|---|
| `forecast_days` | 3 | full local days after today |
| `crash_complete_hours` | 48 | the newest reports in a download are incomplete |
| `crash_age_warn_days` | 7 | a warning appears in every answer |
| `crash_age_max_days` | 84 | tested up to here; later hours get a 503 |
| `forecast_max_age_hours` | 12 | how long an old forecast may be used when the service is down |

The API has no login and listens on `127.0.0.1` only.

## 4. Measurements

**Old crash data** (`reports/api/crash_age.csv`). When reports are missing, the newest complete week is used. Test PR-AUC:

| Age of the crash data | any, 1 h | any, 3 h | injury, 1 h | injury, 3 h |
|---|---:|---:|---:|---:|
| 3 days | 0.6276 | 0.8980 | 0.1625 | 0.3892 |
| 28 days | 0.6267 | 0.8978 | 0.1616 | 0.3883 |
| 84 days | 0.6241 | 0.8964 | 0.1616 | 0.3878 |

The share of Critical hours stays between 8.8 and 9.7 %.

**Forecast service instead of ERA5** (`reports/api/weather_source.csv`, 27 September to 20 November 2026): PR-AUC 0.6522 instead of
0.6527 for any crash and 0.1995 instead of 0.1994 for injuries (1 h). 91 to 95 % of the levels stay the same. For past hours the
service returns its own analysis, so the error of a forecast made days ahead is **not** included.

## 5. Open points

* The local crash data end on 2026-11-03. `accident-risk update -s crashes` renews them; a daily job belongs to P11.
* No login, no rate limit. Needed before the API is opened to a network.

## 6. Code

`src/accident_risk/api/`: `app.py` (endpoints), `service.py` (features, scores, reasons), `weather.py` (forecast), `schemas.py`
(formats), `checks.py` (section 4). Tests: `test/test_api.py`.
