# P6 / P7 progress

Two cloud sessions worked on the branch `models-deep` at the same time, starting on 2026-12-25 (UTC):

* **Chicago runs.** One session has the feature table. Its state is in `doc/P6_P7_RESULTS.md`.
* **Reproduction checks, tests, report code, documentation.** This file.

## Done here

- `models/benchmarks.py`, and the runs of T-GCN, STGCN and GSNet on the papers' own data
  (`reports/benchmarks/`, discussed in `doc/layers/models_layer.md`, section 5)
- reliability curves, significance table and SHAP table in the report; one fixed colour or line pattern per model
- tests for the bootstrap, the reliability table, the benchmarks, and LSTM / T-GCN / STGCN through the runner
  with folds and look-back history
- `doc/layers/models_layer.md`, and updates of the other documents
- full suite: 137 passed, 36 skipped. The skipped tests check `dataset/clean` and the real feature table, which are
  not on this machine

`test/test_models.py` finishes in under 20 s here, also without a thread limit. The laptop run that did not finish
could not be reproduced, so its cause is not confirmed. The tests now use one thread per library.

## Chicago results so far

Test PR-AUC for 2025, mean of the three folds in brackets. Runs of the other session. "open" = not in the
repository when this table was made.

| Model | any 1 h | any 3 h | injury 1 h | injury 3 h |
|---|---:|---:|---:|---:|
| prior | 0.3826 (0.3869) | 0.6958 (0.7045) | 0.0865 (0.0829) | 0.2296 (0.2217) |
| district_rate | 0.4707 (0.4789) | 0.7730 (0.7834) | 0.1133 (0.1086) | 0.2915 (0.2803) |
| historical_rate | 0.6161 (0.6146) | 0.8918 (0.8933) | 0.1512 (0.1437) | 0.3734 (0.3590) |
| logistic_regression | 0.6155 (0.6124) | 0.8876 (0.8885) | 0.1556 (0.1494) | 0.3740 (0.3609) |
| xgboost | 0.6308 (0.6255) | 0.8988 (0.8980) | 0.1623 (0.1550) | 0.3889 (0.3729) |
| lstm | 0.6285 (0.6227) | open | open | open |
| tgcn | 0.6302 (0.6243) | 0.8987 (0.8979) | 0.1627 (0.1536) | 0.3887 (0.3710) |
| stgcn | 0.6322 (0.6266) | open | 0.1632 (0.1542) | open |

No deep model beats XGBoost by the 0.02 PR-AUC of the selection rule in any finished run.

| Phase | State |
|---|---|
| P5 | complete |
| P6 | complete |
| P7 | code, tests and reproduction checks complete; final Chicago runs open as marked above |

## Open

- P7: final runs that are missing in `reports/harness/runs/`, then `harness compare` and `harness report`
  (the session with the data). P7 is complete only after that.
- T-GCN on SZ-taxi ran 600 of 3,000 upstream epochs. The full run needs roughly 11 hours on one core:
  `accident-risk models benchmark -m tgcn --steps 1`.
- The published T-GCN and GSNet numbers come from search excerpts, because arXiv and AAAI were blocked. Check
  them against the papers.

## Rebuilding everything from the public sources

This machine could not do it: its network settings refuse `data.cityofchicago.org`, `overpass-api.de` and
`archive-api.open-meteo.com`. No data was simulated in their place.

```bash
git checkout models-deep
python -m venv .venv && . .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .

# 1. data (the taxi download can take an hour or more; it resumes when restarted)
accident-risk build
accident-risk features

# 2. reference models on the rebuilt table
accident-risk harness run -m prior -m district_rate -m historical_rate -t any -t injury -H 1 -H 3 --folds

# 3. P6: tune, copy the printed parameters to config/config.yaml: harness.model_params.xgboost, then run
accident-risk harness tune -t any -H 1 --trials 20
accident-risk harness run -m logistic_regression -m xgboost -t any -t injury -H 1 -H 3 --folds

# 4. P7: time the first epoch in the log; reduce with -p epochs=... if it is too slow
accident-risk harness run -m lstm -m tgcn -m stgcn -t any -H 1 --folds
accident-risk harness run -m lstm -m tgcn -m stgcn -t any -H 3
accident-risk harness run -m lstm -m tgcn -m stgcn -t injury -H 1 -H 3

# 5. report; run this on the same machine, because the stored predictions are not in git
accident-risk harness compare --reference xgboost
```

Step 3 is already done; the parameters are in `config.yaml`.
