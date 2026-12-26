# P6 / P7 results on the Chicago data

Working file, updated with every push.

## State

- done: feature table loaded (sha256 matches `feature_meta.json`); the three reference models rerun for
  any / injury at 1 h and 3 h, every metric equal to the existing results
- done: XGBoost search (30 trials), parameters in `config.yaml`; logistic regression (converged in 62-65 iterations)
- done: final XGBoost runs (P6 complete)
- done: search for LSTM, T-GCN and STGCN on the validation year (LSTM 9, T-GCN 9, STGCN 8 settings, `reports/harness/search/`)
- running: final runs of the deep models, any / injury at 1 h and 3 h, all with folds
- open: report, significance
