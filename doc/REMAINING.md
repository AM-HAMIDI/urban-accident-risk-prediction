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
| Model selection | P8 | `selection` | **done**, waiting for review, open items below |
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

- [ ] **Owner review** of the two documents (review gate), then merge into `models-deep`.
- [ ] **24 h horizon:** not offered. If the API must have it, use a count target ("more crashes than usual").
- [ ] Before going live, decide whether to refit on data up to 2025. The stored models are the evaluated ones
      (trained up to 2023).
- [ ] Storing works for XGBoost only; the deep models would need `save` / `restore` in their adapters.

## 7. REST API (P9)

- [ ] **Late data (do this first).** Crash reports are incomplete for about two days, taxi trips come in batches weeks apart, and
      the traffic feed stopped on 2026-04-30. With these values missing, the stored models rate up to 26 % of the hours Critical
      instead of 10 %. A version trained on equally late data is right again and loses at most 0.004 PR-AUC
      (`doc/model_comparison.pdf`, section 10; `selection.outage`). It is measured but **not stored yet**: train and
      store it for live use.
- [ ] `/predict`, `/risk-map`, `/ranking`, `/district/{id}/trend`, `/health`.
- [ ] Pydantic schemas, model loaded at start-up (`harness.store.load_model`), contract tests.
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
