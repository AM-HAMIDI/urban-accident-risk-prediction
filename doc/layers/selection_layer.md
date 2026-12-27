# Model selection layer

*Phase P8. Branch `selection`. Status: complete, waiting for the owner's review.*

Two documents hold the content; this page describes the code behind them.

| Document | Content |
|---|---|
| [`doc/model_comparison.pdf`](../model_comparison.pdf) | all results, diagrams and comparisons, the selection, limits |
| [`doc/models_explained.pdf`](../models_explained.pdf) | how every model works, in text, formulas and diagrams |

## 1. Decision

XGBoost is selected for all four tasks (any / injury crash, 1 h / 3 h). The best deep model leads by at most
0.0014 test PR-AUC; the rule needs 0.02 (`config.yaml: selection.min_gain`). `reports/selection/decision.csv` has
the numbers.

## 2. Commands

```bash
accident-risk select rule      # apply the rule to the logged harness runs
accident-risk select train     # train the selected model per task, store and register it (about 4 min)
accident-risk select ablate    # refit without one feature group at a time; continues when interrupted
accident-risk select gates     # T-GCN with the gate defect of its published code corrected
accident-risk select outage    # score the stored models with a live source missing
accident-risk select cost      # size and time per request of every model
accident-risk select report    # figures (reports/selection/figures) and LaTeX tables (doc/tex/generated)
cd doc/tex && latexmk -pdf -outdir=.. model_comparison.tex models_explained.tex
```

`train` needs the feature table; `outage`, `cost` and `report` also need the stored models.

## 3. Stored models

```
trained_models/xgboost_<any|injury>_h<1|3>/
  model.ubj    trees, in XGBoost's own binary format (no pickle, so loading cannot run code)
  card.json    ordered feature list, parameters, class weight, F1 threshold, frozen risk-level cuts, scores,
               feature-table version and hash, library versions, file hashes
```

```python
from accident_risk.harness.store import load_model
model = load_model("trained_models/xgboost_any_h1")
model.predict(rows)            # DataFrame: p, level (Low ... Critical), alert
model.adapter.explain(rows)    # SHAP value per feature
```

* `load_model` refuses files that do not match the hashes in the card. `predict` refuses missing columns, but
  accepts missing values.
* The stored model is the evaluated one (trained on 2018 to 2023, stopped on 2024), so its test scores describe
  this file. It was not refitted on 2025.
* `train` reloads each model and checks that it predicts the same. The difference to the logged harness run is in
  `reports/selection/stored_models.csv` (0 for all four).
* The same directories are registered in MLflow as `accident-risk-<name>`, alias `production`. That registry is local
  and git-ignored; `trained_models/` is the copy that travels with the repository.
* **Not for live data as it arrives today.** Crash, taxi and traffic data come late, and the stored models then rate too
  many hours Critical. See `doc/model_comparison.pdf`, section 10: a version trained on late data is needed for the API.
* Only XGBoost can be stored. Another adapter needs `save` and `restore` (`harness/adapters.py`).

## 4. Code

| File | Content |
|---|---|
| `src/accident_risk/selection.py` | the rule, training, ablation, corrected T-GCN, missing sources, cost |
| `src/accident_risk/selection_report.py` | every figure and table of the two documents |
| `src/accident_risk/harness/store.py` | save and load |
| `src/accident_risk/models/tgcn/adapter.py` | option `gates="district"`; the default is still the published code |
| `src/accident_risk/harness/significance.py` | the bootstrap sorts once instead of 400 times; same result (tested) |
| `test/test_selection.py`, `test/test_models.py` | rule at its limit, stored files, refusal of changed files, ablation restart, missing sources, T-GCN gates |

