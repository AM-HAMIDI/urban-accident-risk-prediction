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

## Chicago results

All runs are finished. Results, settings and limitations: `doc/P6_P7_RESULTS.md`.

| Phase | State |
|---|---|
| P5 | complete |
| P6 | complete |
| P7 | complete; the reproduction check of T-GCN ran a shortened budget (below) |

## Open

- T-GCN on SZ-taxi ran 600 of 3,000 upstream epochs. The full run needs roughly 11 hours on one core:
  `accident-risk models benchmark -m tgcn --steps 1`.
- The published T-GCN and GSNet numbers come from search excerpts, because arXiv and AAAI were blocked. Check
  them against the papers.

## Rebuilding everything from the public sources

The feature table used for the runs is on the data-only branch `data-features`. Rebuilding it from the
sources was not possible on the cloud machines: their network settings refuse `data.cityofchicago.org`, `overpass-api.de` and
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
accident-risk harness run -m lstm -m tgcn -m stgcn -t any -t injury -H 1 -H 3 --folds

# 5. report; run this on the same machine, because the stored predictions are not in git
accident-risk harness compare --reference xgboost
```

The tuning in step 3 is already done; the parameters are in `config.yaml`.
