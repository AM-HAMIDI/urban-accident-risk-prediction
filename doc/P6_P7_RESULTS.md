# P6 / P7 results on the Chicago data

All planned runs are finished: five learned and three reference models, for any crash and injury crash at 1 h
and 3 h, each with the three rolling folds. The scores below are measured on the test year 2025.

**Result.** No deep model beats XGBoost by the 0.02 test PR-AUC of the project's rule. The largest gap is
+0.0014 (STGCN, any crash, 1 h). XGBoost, T-GCN and STGCN are practically tied; the LSTM is slightly but
consistently behind. Nothing was selected or registered, because that is phase P8.

Branch `models-deep`; the last commit with new runs is `87d7a01`, later ones change documentation only. Full test
suite on this machine: 137 passed, 36 skipped (35 need `dataset/clean`, which is
not on the data branch; one needs the GSNet code, which is not in git).

| Phase | State |
|---|---|
| P5 test harness | complete: reference runs repeated, reliability curves and significance table in the report |
| P6 baselines | complete |
| P7 advanced models | complete for the Chicago runs; one reproduction check ran a shortened budget (section 8) |

## 1. Results

| Target | Model | Test PR-AUC | ROC-AUC | Brier | Folds PR-AUC | Fit, s |
|---|---|---:|---:|---:|---:|---:|
| any, 1 h | stgcn | 0.6322 | 0.7432 | 0.1961 | 0.6266 ± 0.0089 | 900 |
| any, 1 h | xgboost | 0.6308 | 0.7420 | 0.1964 | 0.6255 ± 0.0088 | 44 |
| any, 1 h | tgcn | 0.6302 | 0.7417 | 0.1965 | 0.6243 ± 0.0080 | 242 |
| any, 1 h | lstm | 0.6285 | 0.7409 | 0.1968 | 0.6227 ± 0.0088 | 990 |
| any, 1 h | historical_rate | 0.6161 | 0.7331 | 0.1995 | 0.6146 ± 0.0067 | 0 |
| any, 1 h | logistic_regression | 0.6155 | 0.7303 | 0.2001 | 0.6124 ± 0.0077 | 18 |
| any, 1 h | district_rate | 0.4707 | 0.6049 | 0.2287 | 0.4789 ± 0.0038 | 0 |
| any, 1 h | prior | 0.3826 | 0.5000 | 0.2362 | 0.3869 ± 0.0024 | 0 |
| any, 3 h | stgcn | 0.8989 | 0.8018 | 0.1606 | 0.8977 ± 0.0037 | 617 |
| any, 3 h | xgboost | 0.8988 | 0.8014 | 0.1606 | 0.8980 ± 0.0038 | 48 |
| any, 3 h | tgcn | 0.8987 | 0.8012 | 0.1606 | 0.8979 ± 0.0043 | 263 |
| any, 3 h | lstm | 0.8981 | 0.7999 | 0.1612 | 0.8972 ± 0.0039 | 437 |
| any, 3 h | historical_rate | 0.8918 | 0.7932 | 0.1631 | 0.8933 ± 0.0033 | 0 |
| any, 3 h | logistic_regression | 0.8876 | 0.7819 | 0.1675 | 0.8885 ± 0.0032 | 17 |
| any, 3 h | district_rate | 0.7730 | 0.6150 | 0.2044 | 0.7834 ± 0.0012 | 0 |
| any, 3 h | prior | 0.6958 | 0.5000 | 0.2117 | 0.7045 ± 0.0006 | 0 |
| injury, 1 h | stgcn | 0.1632 | 0.6834 | 0.0764 | 0.1542 ± 0.0112 | 574 |
| injury, 1 h | tgcn | 0.1627 | 0.6820 | 0.0764 | 0.1536 ± 0.0117 | 154 |
| injury, 1 h | xgboost | 0.1623 | 0.6828 | 0.0764 | 0.1550 ± 0.0117 | 22 |
| injury, 1 h | lstm | 0.1604 | 0.6804 | 0.0764 | 0.1538 ± 0.0119 | 447 |
| injury, 1 h | logistic_regression | 0.1556 | 0.6725 | 0.0767 | 0.1494 ± 0.0117 | 16 |
| injury, 1 h | historical_rate | 0.1512 | 0.6670 | 0.0768 | 0.1437 ± 0.0115 | 0 |
| injury, 1 h | district_rate | 0.1133 | 0.5856 | 0.0785 | 0.1086 ± 0.0064 | 0 |
| injury, 1 h | prior | 0.0865 | 0.5000 | 0.0791 | 0.0829 ± 0.0045 | 0 |
| injury, 3 h | xgboost | 0.3889 | 0.6910 | 0.1628 | 0.3729 ± 0.0216 | 30 |
| injury, 3 h | tgcn | 0.3887 | 0.6905 | 0.1632 | 0.3710 ± 0.0220 | 145 |
| injury, 3 h | stgcn | 0.3881 | 0.6904 | 0.1631 | 0.3703 ± 0.0224 | 457 |
| injury, 3 h | lstm | 0.3866 | 0.6899 | 0.1631 | 0.3712 ± 0.0210 | 343 |
| injury, 3 h | logistic_regression | 0.3740 | 0.6775 | 0.1648 | 0.3609 ± 0.0216 | 17 |
| injury, 3 h | historical_rate | 0.3734 | 0.6797 | 0.1646 | 0.3590 ± 0.0210 | 0 |
| injury, 3 h | district_rate | 0.2915 | 0.5921 | 0.1738 | 0.2803 ± 0.0141 | 0 |
| injury, 3 h | prior | 0.2296 | 0.5000 | 0.1772 | 0.2217 ± 0.0101 | 0 |

Folds: mean ± standard deviation of the PR-AUC over the validation years 2022, 2023 and 2024. Precision,
recall, risk levels and figures are in `reports/harness/comparison.md`.

Logistic regression does not clearly improve on `historical_rate`: it is level at any crash 1 h and injury 3 h,
0.004 lower at any crash 3 h and 0.004 higher at injury 1 h. XGBoost and the deep models gain 0.006 to 0.016
PR-AUC over `historical_rate`.

## 2. Difference from XGBoost

Test PR-AUC minus XGBoost, with a 95 % interval from a paired bootstrap over 53 weeks (200 draws):

| Model | any, 1 h | any, 3 h | injury, 1 h | injury, 3 h |
|---|---:|---:|---:|---:|
| stgcn | +0.0014 (+0.0002 … +0.0032) | +0.0001 (-0.0004 … +0.0007) | +0.0009 (-0.0003 … +0.0020) | -0.0009 (-0.0027 … +0.0008) |
| tgcn | -0.0006 (-0.0018 … +0.0005) | -0.0001 (-0.0006 … +0.0004) | +0.0004 (-0.0011 … +0.0020) | -0.0002 (-0.0021 … +0.0015) |
| lstm | -0.0023 (-0.0031 … -0.0014) | -0.0007 (-0.0012 … -0.0002) | -0.0019 (-0.0030 … -0.0010) | -0.0023 (-0.0040 … -0.0006) |
| logistic_regression | -0.0153 (-0.0170 … -0.0139) | -0.0111 (-0.0122 … -0.0101) | -0.0067 (-0.0083 … -0.0053) | -0.0149 (-0.0175 … -0.0120) |
| historical_rate | -0.0147 (-0.0189 … -0.0111) | -0.0069 (-0.0094 … -0.0047) | -0.0111 (-0.0137 … -0.0082) | -0.0156 (-0.0203 … -0.0107) |

* **STGCN:** the interval excludes 0 only for any crash at 1 h, and that gap is a fourteenth of the 0.02 rule.
* **T-GCN:** cannot be told apart from XGBoost on any task.
* **LSTM:** significantly below XGBoost on all four tasks, by 0.0007 to 0.0023.

The bootstrap covers the choice of test weeks, not the randomness of training. For that, any crash at 1 h was
repeated with two more seeds (`reports/harness/seeds.csv`; reproduce with `-p seed=1`). Test PR-AUC for seeds
0, 1, 2:

| Model | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| stgcn | 0.6322 | 0.6312 | 0.6328 |
| xgboost | 0.6308 | 0.6306 | 0.6306 |
| tgcn | 0.6302 | 0.6299 | 0.6303 |
| lstm | 0.6285 | 0.6290 | 0.6295 |

The order is the same for every seed. The table in section 1 uses seed 0, the default.

## 3. Settings and budgets

Machine: 4 CPU cores, 16 GB of memory, no GPU. All choices were made on the validation year 2024, for any crash
at 1 h, and then used unchanged for the other tasks and the folds. The test year was not used for any choice.

* **Data.** The feature table of 2026-11-26 (1,673,298 rows, 51 features); its sha256 matches
  `feature_meta.json`. The 12 repeated reference runs equal the earlier ones in every metric.
* **Logistic regression.** Defaults (C = 0.1). It converged in 62 to 65 of at most 200 iterations. Not tuned.
* **XGBoost.** 30 Optuna trials on the training years 2021 to 2023: validation PR-AUC 0.6339, depth 7, learning
  rate 0.05. A separate 30-trial search for injury at 1 h reached 0.1698; the shared parameters give 0.1690
  there (trained on all years), so one set is kept for all tasks.
* **Deep models.** One epoch is 12,800 random hours of the 51,168 training hours. It takes about 40 s (LSTM), 31 s
  (STGCN) and 17 s (T-GCN, 12 h window) with one thread per job and four jobs at a time. Budget: at most 30
  epochs, patience 4. The chosen settings are in `config.yaml: harness.model_params`.

Search for the deep models, one parameter at a time, plus one combination for T-GCN and
STGCN (`accident-risk harness search`):

| Model | Setting changed from the default | Validation PR-AUC | Best epoch / run |
|---|---|---:|---:|
| lstm | **weight_decay 0.01** | **0.6324** | 19 / 23 |
| lstm | window 48 | 0.6324 | 19 / 23 |
| lstm | none (lr 0.001) | 0.6324 | 19 / 23 |
| lstm | hidden 128 | 0.6319 | 11 / 15 |
| lstm | lr 0.003 | 0.6316 | 14 / 18 |
| lstm | lr 0.0003 | 0.6316 | 19 / 23 |
| lstm | window 12 | 0.6316 | 11 / 15 |
| lstm | hidden 32 | 0.6315 | 19 / 23 |
| lstm | dropout 0.4, window 24 | 0.6314 | 11 / 15 |
| tgcn | **window 6** | **0.6335** | 19 / 23 |
| tgcn | weight_decay 0.01 | 0.6333 | 19 / 23 |
| tgcn | none (lr 0.001) | 0.6333 | 19 / 23 |
| tgcn | window 24 | 0.6333 | 20 / 24 |
| tgcn | dropout 0.4, window 6 | 0.6331 | 19 / 23 |
| tgcn | hidden 128 | 0.6324 | 11 / 15 |
| tgcn | lr 0.003 | 0.6321 | 11 / 15 |
| tgcn | hidden 32 | 0.6317 | 20 / 24 |
| tgcn | lr 0.0003 | 0.6312 | 30 / 30 |
| stgcn | **lr 0.0003** | **0.6351** | 19 / 23 |
| stgcn | dropout 0.5 | 0.6351 | 18 / 22 |
| stgcn | dropout 0.5, lr 0.0003 | 0.6344 | 19 / 23 |
| stgcn | dropout 0.1 | 0.6339 | 11 / 15 |
| stgcn | none (lr 0.001) | 0.6338 | 9 / 13 |
| stgcn | weight_decay 0.01 | 0.6338 | 8 / 12 |
| stgcn | window 24 | 0.6337 | 11 / 15 |
| stgcn | lr 0.003 | 0.6337 | 11 / 15 |

The settings of one model differ by at most 0.0023, similar to the spread between seeds, so the winner is not
clearly better than the runner-up. T-GCN with lr 0.0003 was still improving at the last epoch; it was not extended.

**Convergence.** In none of the 48 final fits (12 main, 36 folds) was the best epoch the last one. All main fits
stopped early. Two T-GCN folds (any, 1 h) used all 30 epochs, with their best at 27 and 28.

## 4. Calibration

The reliability curves are in `reports/harness/figures/reliability_*.png`.

* **Any crash:** all learned models are close to the diagonal. The mean gap over ten bins is 0.004 to 0.016.
* **Injury:** all models predict too little, by about 0.01 at 1 h and 0.02 at 3 h (LSTM at 1 h: 0.003). The
  reference models do the same, because injury crashes were more frequent in 2025 (8.65 % of
  district-hours) than in the training years.
* The Brier scores of XGBoost and the deep models differ by at most 0.0007.

## 5. Training time

The fit times in section 1 are for the main fit. **They are not directly comparable:** XGBoost used all 4 cores,
the deep models one core each with four jobs running. On one core under the same load XGBoost took about 140 s
for any crash at 1 h, against 242 s for T-GCN, 900 s for STGCN and 990 s for the LSTM.

## 6. Most important features (XGBoost, mean absolute SHAP value)

| Task | Top five |
|---|---|
| any, 1 h | hour, hour_cos, crash_7d_mean, hour_sin, speed_typical |
| any, 3 h | hour, hour_cos, crash_7d_mean, speed_typical, dow |
| injury, 1 h | hour, hour_sin, crash_7d_mean, hour_cos, w_temperature_2m |
| injury, 3 h | hour, hour_cos, crash_7d_mean, w_temperature_2m, hour_sin |

Time of day and the crash level of the last week dominate. The full tables are `shap_importance.csv` in each
XGBoost run directory. Correlated features such as `hour` and `hour_cos` share their importance.

## 7. Limitations

* **Skipped:** the 24 h horizon for all learned models. `y_any_h24` is positive in 99.95 % of rows, so it cannot
  rank models.
* The searches had different sizes: 30 trials for XGBoost, 8 or 9 settings per deep model.
* The parameters were tuned for any crash at 1 h only. Tuning on 2024 makes the third fold slightly optimistic for
  every tuned model.
* Extra seeds exist for any crash at 1 h only.
* Weather enters as the observed value of the predicted hour. Live forecasts would lower all scores.
* These runs were logged to `reports/harness/runs/` only, not to MLflow. The per-row predictions that
  `harness compare` needs are not in git and must be recreated by running the models.

## 8. Open items

* T-GCN on its own benchmark (SZ-taxi) ran 600 of 3,000 upstream epochs, to save time (`doc/P6_P7_PROGRESS.md`).
* The published numbers of T-GCN and GSNet come from search excerpts and need a check against the papers.
* Model selection, feature ablation and the 24 h decision belong to P8.

## 9. Reproducing

```bash
accident-risk harness run -m prior -m district_rate -m historical_rate -m logistic_regression -m xgboost \
    -m lstm -m tgcn -m stgcn -t any -t injury -H 1 -H 3 --folds     # parameters come from config.yaml
accident-risk harness compare --reference xgboost                   # significance table and report
```
