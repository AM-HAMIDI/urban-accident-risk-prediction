"""Phase 5: the common test harness.

split     chronological train / validation / test split and rolling-origin folds, purged by h hours
adapters  the interface every model implements (fit / predict_proba), registry, reference models
evaluate  the single evaluator: PR-AUC, ROC-AUC, Brier, P/R/F1, risk levels, error breakdowns
tracking  MLflow tracking with a local JSON fallback
runner    load features -> split -> fit -> predict -> evaluate -> log, for any registered model
report    comparison table and PR curves over all logged runs
"""
