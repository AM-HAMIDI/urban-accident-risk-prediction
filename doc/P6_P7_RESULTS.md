# P6 / P7 results on the Chicago data

Working file, updated with every push.

## State

- done: feature table loaded (sha256 matches `feature_meta.json`); the three reference models rerun for
  any / injury at 1 h and 3 h, every metric equal to the existing results
- done: XGBoost search (30 trials), parameters in `config.yaml`; logistic regression (converged in 62-65 iterations)
- done: final XGBoost runs (P6 complete)
- running: search for LSTM, T-GCN and STGCN on the validation year
- open: P7 final runs, report, significance
