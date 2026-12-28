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
| Baselines (LR, XGBoost) | P6 | `models-deep` | **done** |
| Advanced models (LSTM, T-GCN, STGCN, GSNet reference) | P7 | `models-deep` | **done**, open items below |
| Model selection | P8 | `selection` | **done**, open items below |
| REST API (FastAPI) | P9 | `api` → merged into `models-deep` | **done**, open items below |
| Dashboard (Streamlit) | P10 | `dashboard` → merged into `models-deep` | **done** |
| Packaging (Docker, CI) | P11 | `deploy` | **done** |
| Tehran transfer and final report | P12 | `deploy` | **done**, no Tehran map: no public crash data |

---

## 1. Data layer (P0–P3), done

Open items:

- [ ] **Apply the pending upstream updates.** On 2026-11-27, `update --check-only` reported newer
      versions of `crashes` (upstream 2026-11-26) and `roads`. Run
      `accident-risk update --ignore-period` shortly before the final model training, so the
      archive / retention cycle has also been exercised once on real data.
- [x] **Pin requirements.** The tested versions are in `requirements.lock`.
- [ ] **Taxi drop-offs.** Only pickups are downloaded (`include_dropoff: false`). The design
      mentions both pickup and drop-off counts. Enabling drop-offs roughly doubles the taxi download
      (~1 h). Decide whether it is needed after the feature ablation (P8).
- [ ] **Ride-hailing (TNP) trips** are not included; taxi pickups are the only demand proxy.
      Optional extension (Chicago portal `m6dm-c72p`, 2018–).
- [ ] **Traffic Tracker stopped upstream on 2026-04-30** and is missing 2023-10, 2024-04 and
      2024-05. The feature layer must handle the missing period (see section 2). Check before the
      presentation whether the city has resumed the feed.
- [x] **Scheduled updates.** The `updater` container renews crashes and weather every day (P11).
- [ ] **Owner review** of `reports/data_report.html` and `reports/data_quality/quality_report.md`
      (the review gate in the phasing plan).

## 2. Feature layer (P4), done (`doc/layers/harness_layer.md`)

Done: crash → district / nearest road, area-weighted traffic and taxi alignment, road statistics,
22 × hour grid with 51 features in 7 groups, targets for any / injury × 1 / 3 / 24 h, feature
checks, leakage tests.

Open items:

- [x] **24 h horizon is degenerate** (not offered, see section 6)**.** `y_any_h24` is positive in 99.95 % of district-hours and
      `y_injury_h24` in 84 %. Decide in P8: drop it, use a count threshold, or predict at beat
      level.
- [ ] **Weather as a perfect forecast.** Training uses the ERA5 value of the predicted hour; the
      API uses a forecast source. Still open: quantify the optimism with a forecast-noise ablation (P8).
- [x] **Traffic after 2026-04-30** is missing upstream. The live models do not read current speeds.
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
- [x] Significance of differences between models (e.g. a block bootstrap over weeks for the
      PR-AUC gap), to support the 0.02 selection rule in P8. Done: `harness compare`, table in
      `reports/harness/comparison.md`.
- [x] Probability calibration check (reliability curve) in the report.

## 4. Baselines (P6), done (`doc/layers/models_layer.md`)

- [x] Logistic Regression floor (scaled features, class weights).
- [x] XGBoost with `scale_pos_weight`, Optuna tuning on the validation year.
- [x] SHAP export: global importance per run (`shap_importance.csv`); reasons per prediction with
      `XGBoost.explain`.

## 5. Advanced models (P7), done (`doc/P6_P7_RESULTS.md`)

- [x] Reproduction check of each reference repository on its own published data (T-GCN, STGCN,
      GSNet).
- [x] **Run LSTM, T-GCN and STGCN on the Chicago table**: any and injury at 1 h and 3 h, with folds.
- [ ] T-GCN reproduction check with the full 3,000 epochs (600 were run; about 11 h on one core).
- [ ] Check the published T-GCN and GSNet numbers against the papers (they come from search excerpts).
- [x] LSTM adapter (windows `[k × F]` per district).
- [x] T-GCN adapter (tensor `[T × 22 × F]` + shared-border adjacency, sigmoid head), the primary
      model.
- [x] STGCN adapter (same tensor; no V/W files needed: the PyTorch port takes the matrix directly).
- [x] GSNet run on its own Chicago benchmark, as a reference point only.
- [x] GPU / runtime budget: a CPU is enough (at most 1 min per epoch on one core).

## 6. Model selection (P8), done (`doc/layers/selection_layer.md`)

- [x] Ablation per feature group (`reports/selection/ablation.csv`).
- [x] Error analysis by district, hour, weekday / weekend, weather and month.
- [x] Cost table (training time, time per request, stored size).
- [x] Selection rule: a deep model must beat XGBoost by ≥ 0.02 test PR-AUC, otherwise the simpler
      model wins. **XGBoost is selected for all four tasks.**
- [x] Freeze the risk-level thresholds and register the selected model (`trained_models/`, MLflow).
- [x] Documents: `doc/model_comparison.pdf`, `doc/models_explained.pdf`.
- [x] T-GCN gate defect in the published code: corrected version trained, does not change the choice.

Open items:

- [x] Owner review of the two documents, merged into `models-deep` (2026-12-28).
- [ ] **24 h horizon:** not offered. If the API must have it, use a count target ("more crashes than usual").
- [ ] Before going live, decide whether to refit on data up to 2025. The stored models are the evaluated ones
      (trained up to 2023).
- [ ] Storing works for XGBoost only; the deep models would need `save` / `restore` in their adapters.

## 7. REST API (P9), done (`doc/layers/api_layer.md`)

- [x] `/predict`, `/risk-map`, `/ranking`, `/district/{id}/trend`, `/health`, with the `*_live` models.
- [x] Pydantic schemas, models loaded at start-up, contract tests.
- [x] Online features from the P4 module; identical to the training rows for past hours.
- [x] Weather forecast, and a measured limit for old crash data (84 days).
- [x] Owner review, merged into `models-deep` (2026-12-28).
- [ ] Run `accident-risk update -s crashes`: the local crash data end on 2026-11-03.
- [ ] Error of a forecast made days ahead: not measured.
- [ ] Login and rate limit before the API is opened to a network.

## 8. Dashboard (P10), done (`doc/layers/dashboard_layer.md`)

- [x] Sidebar, 22-district map Low → Critical, ranking, district details with trend, inputs and reasons; talks only to the API.
- [x] Owner review, merged into `models-deep` (2026-12-28).

## 9. Packaging (P11), done (`doc/layers/deploy_layer.pdf`)

- [x] Dockerfiles, `docker compose up` for API + dashboard.
- [x] Scheduled `accident-risk update` job.
- [x] CI running the unit tests (data tests skip when no data is present).

## 10. Tehran transfer and report (P12), done (`doc/final_report.pdf`)

- [x] `config/tehran.yaml` skeleton, listing which Tehran data exists and which does not. No loader
      stubs: section 8 of the report lists the code that is missing.
- [x] Final report: model comparison, PR curves, risk-level confusion matrix, per-district error
      map, limitations.

---

## Final verification before the presentation

- [x] Fresh clone → install → `pytest` passes: GitHub CI on `c0d95a9` (49 data tests skipped there); all 270 pass locally
      (2026-12-28).
- [ ] `accident-risk update --ignore-period` on the local dataset, all six sources. `accident-risk validate` passes on the
      current data (44 / 44); the daily update was tested in the containers for crashes and weather only.
- [ ] Optional: features rebuilt from updated clean data and every model run again. All published results belong to the
      data of 2026-11-26, so this would change every number.
- [x] Selected model registered; API `/health` OK; dashboard shows all 22 districts.
- [x] `docker compose up` works from an empty copy (2026-12-28, first start 8 minutes).
- [x] The numbers of `doc/final_report.pdf` match the result files (2026-12-28).
- [ ] Open items of every section above either done or listed as a known limitation in the
      report.
