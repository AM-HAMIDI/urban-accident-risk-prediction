# Remaining work and open items per layer

This is the working list of everything that is still missing, incomplete or deferred. Each layer
has its own section. The **final verification** checklist at the end must be completed before the
presentation. Tick an item (`[x]`) when it is done and note the commit.

Phase numbers refer to `doc/project_phasing.pdf`.

| Layer | Phases | Branch | Status |
|---|---|---|---|
| Data (acquire, clean, update) | P0–P3 | `dataset` → merged into `main` | **done**, open items below |
| Align and build features | P4 | `harness` | **done**, open items below |
| Test harness | P5 | `harness` | **done**, open items below |
| Baselines (LR, XGBoost) | P6 | `models-deep` | code and tests done, Chicago runs open |
| Advanced models (LSTM, T-GCN, STGCN, GSNet reference) | P7 | `models-deep` | code and tests done, reproduction checks running, Chicago runs open |
| Model selection | P8 | `selection` | not started |
| REST API (FastAPI) | P9 | `api` | not started |
| Dashboard (Streamlit) | P10 | `dashboard` | not started |
| Packaging (Docker, CI) | P11 | `deploy` | not started |
| Tehran transfer and final report | P12 | `tehran` | not started |

---

## 1. Data layer (P0–P3), done

Open items:

- [ ] **Apply the pending upstream updates.** On 2026-11-27, `update --check-only` reported newer
      versions of `crashes` (upstream 2026-11-26) and `roads`. Run
      `accident-risk update --ignore-period` shortly before the final model training, so the
      archive / retention cycle has also been exercised once on real data.
- [ ] **Pin requirements.** `requirements.txt` has minimum versions only. Freeze the tested
      versions (`pip freeze > requirements.lock`) at the final verification.
- [ ] **Taxi drop-offs.** Only pickups are downloaded (`include_dropoff: false`). The design
      mentions both pickup and drop-off counts. Enabling drop-offs roughly doubles the taxi download
      (~1 h). Decide whether it is needed after the feature ablation (P8).
- [ ] **Ride-hailing (TNP) trips** are not included; taxi pickups are the only demand proxy.
      Optional extension (Chicago portal `m6dm-c72p`, 2018–).
- [ ] **Traffic Tracker stopped upstream on 2026-04-30** and is missing 2023-10, 2024-04 and
      2024-05. The feature layer must handle the missing period (see section 2). Check before the
      presentation whether the city has resumed the feed.
- [ ] **Scheduled updates.** `update` runs on demand only. A scheduled job (cron / container) is
      part of P11.
- [ ] **Owner review** of `reports/data_report.html` and `reports/data_quality/quality_report.md`
      (the review gate in the phasing plan).

## 2. Feature layer (P4), done (`doc/layers/harness_layer.md`)

Done: crash → district / nearest road, area-weighted traffic and taxi alignment, road statistics,
22 × hour grid with 51 features in 7 groups, targets for any / injury × 1 / 3 / 24 h, feature
checks, leakage tests.

Open items:

- [ ] **24 h horizon is degenerate.** `y_any_h24` is positive in 99.95 % of district-hours and
      `y_injury_h24` in 84 %. Decide in P8: drop it, use a count threshold, or predict at beat
      level.
- [ ] **Weather as a perfect forecast.** Training uses the ERA5 value of the predicted hour; the
      API must use a forecast source. Quantify the optimism with a forecast-noise ablation (P8).
- [ ] **Traffic after 2026-04-30** is missing upstream. Live predictions need a replacement
      source, or must run with `traffic_available = 0`.
- [ ] Holidays: US federal holidays only; Chicago-specific events (marathon, parades) are not
      modelled.
- [ ] Optional features not built yet: crash counts per road class near the hour (from
      `crash_roads.parquet`), sunrise / sunset (darkness), school calendar.

## 3. Test harness (P5), done (`doc/layers/harness_layer.md`)

Done: chronological split with h-hour purge, 3 rolling-origin folds, adapter interface + registry,
train-only preprocessor, reference models (`prior`, `district_rate`, `historical_rate`), single
evaluator (PR-AUC, ROC-AUC, Brier, P/R/F1 at a validation threshold, frozen risk levels,
breakdowns), MLflow + local tracking, comparison report, CLI.

Open items:

- [x] Window / tensor helpers for the sequence and graph adapters (`[k × F]` windows,
      `[T × 22 × F]` tensors with look-back context across period boundaries); build them with
      the first deep adapter in P7. Done in `models/sequence.py` and `harness/runner.py`.
- [ ] Significance of differences between models (e.g. a block bootstrap over weeks for the
      PR-AUC gap), to support the 0.02 selection rule in P8. Code and tests done (`harness compare`);
      the table appears in the report after the Chicago runs.
- [ ] Probability calibration check (reliability curve) in the report. Code and tests done; the figures
      appear after the Chicago runs.

## 4. Baselines (P6), code done (`doc/layers/models_layer.md`)

The adapters are written and tested. An item is ticked when it has also been run on the Chicago table.

- [ ] **Rebuild the data and run the models** (commands in `doc/P6_P7_PROGRESS.md`).
- [ ] Logistic Regression floor (scaled features, class weights).
- [ ] XGBoost with `scale_pos_weight`, Optuna tuning on the validation year.
- [ ] SHAP export (global importance + per-prediction reasons for the dashboard).

## 5. Advanced models (P7)

- [ ] Reproduction check of each reference repository on its own published data (T-GCN, STGCN,
      GSNet).
- [ ] **Run LSTM, T-GCN and STGCN on the Chicago table** (commands in `doc/P6_P7_PROGRESS.md`).
- [x] LSTM adapter (windows `[k × F]` per district).
- [x] T-GCN adapter (tensor `[T × 22 × F]` + shared-border adjacency, sigmoid head), the primary
      model.
- [x] STGCN adapter (same tensor; no V/W files needed: the PyTorch port takes the matrix directly).
- [ ] GSNet run on its own Chicago benchmark, as a reference point only.
- [x] GPU / runtime budget: a CPU is enough (at most 1 min per epoch on one core).

## 6. Model selection (P8)

- [ ] Ablation per feature group (weather, traffic, calendar, neighbours).
- [ ] Error analysis by district, hour, weekday / weekend and weather.
- [ ] Cost table (training time, prediction latency, adapter size).
- [ ] Selection rule: a deep model must beat XGBoost by ≥ 0.02 test PR-AUC, otherwise the simpler
      model wins.
- [ ] Freeze the risk-level thresholds and register the selected model.

## 7. REST API (P9)

- [ ] `/predict`, `/risk-map`, `/ranking`, `/district/{id}/trend`, `/health`.
- [ ] Pydantic schemas, model loaded from the registry at start-up, contract tests.
- [ ] Online feature computation reusing the P4 feature module (no training/serving skew).

## 8. Dashboard (P10)

- [ ] Sidebar (date, time, horizon), 22-district choropleth Low → Critical, ranking table,
      district drill-down with trend, inputs and SHAP reasons; talks only to the API.

## 9. Packaging (P11)

- [ ] Dockerfiles, `docker-compose up` for API + dashboard.
- [ ] Scheduled `accident-risk update` job.
- [ ] CI running the unit tests (data tests skip when no data is present).

## 10. Tehran transfer and report (P12)

- [ ] `config/tehran.yaml` skeleton and loader stubs for every source group, listing which Tehran
      data exists and which does not.
- [ ] Final report: model comparison, PR curves, risk-level confusion matrix, per-district error
      map, limitations.

---

## Final verification before the presentation

- [ ] Fresh clone → `pip install -r requirements.txt && pip install -e .` → `pytest` passes.
- [ ] `accident-risk update --ignore-period` → `accident-risk validate` shows all checks PASS.
- [ ] Features rebuilt from the updated clean data; leakage tests pass.
- [ ] Harness re-run for every registered model on the final data; comparison report regenerated.
- [ ] Selected model registered; API `/health` OK; dashboard shows all 22 districts.
- [ ] `docker-compose up` works on a clean machine.
- [ ] Every document in `doc/` matches the final numbers (`dataset_layer.md`, `harness_layer.md`,
      phasing and design PDFs).
- [ ] Open items of every section above either done or listed as a known limitation in the
      report.
