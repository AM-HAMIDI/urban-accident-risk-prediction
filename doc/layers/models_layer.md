# Models layer

*Intelligent urban accident risk prediction — Chicago reference implementation.*
*Phases P6 (baselines) and P7 (advanced models). Branch `models-deep`.*
*Status: complete. All models have been run on the Chicago table (section 6; details in
`doc/P6_P7_RESULTS.md`).*

---

## 1. Models, sources and licences

| Model | Phase | Upstream source | Licence | What runs |
|---|---|---|---|---|
| `logistic_regression` | P6 | scikit-learn 1.9.1 | BSD-3-Clause | the installed library; `upstream/` is its source |
| `xgboost` | P6 | XGBoost 3.5.0 | Apache-2.0 | the installed library; `upstream/` is its source |
| `lstm` | P7 | PyTorch 2.16.0 | BSD-3-Clause | the installed library; `upstream/` is its source |
| `tgcn` | P7 | [lehaifeng/T-GCN](https://github.com/lehaifeng/T-GCN), authors' PyTorch code | MIT | `upstream/` |
| `stgcn` | P7 | [hazdzz/STGCN](https://github.com/hazdzz/STGCN), PyTorch port | LGPL-2.1 | `upstream/` |
| | | [VeritasYin/STGCN_IJCAI-18](https://github.com/VeritasYin/STGCN_IJCAI-18), authors' TensorFlow 1 code | BSD-2-Clause | nothing; `upstream_tf1/` is kept for comparison |
| GSNet | P7 | [wanhuaiyu/GSNet](https://github.com/wanhuaiyu/GSNet) | **none stated** | only the reproduction check |

GSNet has no licence, so its code is never committed. `accident-risk models fetch` downloads it into a
git-ignored directory. It has no adapter: it needs a 20 × 20 city grid, and we predict for police
districts. It is a reference point only, as the design document decides.

## 2. Directory layout

```
src/accident_risk/models/
  <model>/SOURCE.json   repository, commit, licence and git blob hash of every upstream file
  <model>/upstream/     the authors' code, unmodified
  <model>/adapter.py    the only code we write for the model
  _template/            starting point for a new model
  upstream.py           imports an upstream repository without leaking its module names
  sequence.py           look-back windows and training loop of the deep models
  fetch.py              download and hash check of the pinned files
  benchmarks.py         reproduction checks (section 5)
  xgboost/tune.py       Optuna search on the validation year
  search.py             settings of the deep models, scored on the validation year
```

`accident-risk models verify` compares every file with its pinned hash. The tests do the same, so an edit
under `upstream/` fails the suite.

## 3. Adding a model

1. Copy `_template/` to `models/<name>/`.
2. Fill in `SOURCE.json` and run `accident-risk models fetch -m <name>`.
3. Complete one of the two adapters in `adapter.py`. A sequence or graph model only builds its network.
4. Add the name to `ADAPTERS` in `models/__init__.py`. The contract tests then cover it.
5. Add tests for what is special about the model.

## 4. Adapters

**Common rules.** Scalers, imputers and encoders see training rows only. `X_val` is used for early stopping
and nothing else. When there is no validation period (rolling folds), the last 10 % of the training hours is
held out for early stopping, with a 24-hour gap. Class weights are undone afterwards, so the output is a real
probability.

| Adapter | Design |
|---|---|
| `logistic_regression` | standardised features; district, hour, weekday and month as one-hot columns; class weights |
| `xgboost` | histogram trees; missing values passed on as they are; `scale_pos_weight` = class ratio; number of trees from early stopping on PR-AUC; exact TreeSHAP values |
| `lstm` | one sequence of 24 hours per district with shared weights; it cannot see neighbouring districts |
| `tgcn` | the authors' cell and Laplacian; 12 hours. Their graph convolution reads one value per node, so a subclass widens it to F features. With F = 1 it gives exactly the upstream output (tested) |
| | **Defect in the upstream cell:** it splits the gate values along the district list instead of per district, so nearly every district gets gates computed for another one. Default `gates="upstream"` keeps the published code; `gates="district"` follows the equations of the paper. Comparison: `doc/model_comparison.pdf`, section 6 |
| `stgcn` | the upstream network unmodified, with F input channels; 12 hours; scaled Chebyshev Laplacian |

**Windows.** The deep models read `[batch, hours, districts, features]`. The window for hour t ends at t. At
the start of a period the window reaches into the hours before it. The runner supplies these as features
without labels (`set_history`), which is what a live system would have. The graph is the shared-border
adjacency of the districts, given by `set_graph`.

**Training.** Binary cross-entropy, AdamW, at most 30 epochs of 12,800 random hours, early stopping on
PR-AUC with patience 4 (`config.yaml`; the adapter defaults are 15 and 3). One epoch takes about 40 s (LSTM), 31 s
(STGCN) or 17 s (T-GCN) on **one** CPU core with four jobs running. A GPU is not needed.
`accident-risk harness search -m MODEL -s key=value,key=value` scores settings on the validation year.

**Parameters.** Defaults are in each adapter. `config.yaml: harness.model_params.<model>` overrides them, and
`-p key=value` on the command line overrides both.

## 5. Reproduction checks

Question: does the upstream code, called from this repository, reach the numbers of its paper on the paper's
data? Split, scaling, loss, optimiser and hyperparameters follow each repository. Only the training loop is
ours. Results are in `reports/benchmarks/`.

```bash
accident-risk models fetch
accident-risk models benchmark -m tgcn --steps 1 --epochs 600
accident-risk models benchmark -m stgcn --steps 3
accident-risk models benchmark -m gsnet
```

| Model, data | Metric | Measured here | Published | Repeating the last value |
|---|---|---:|---:|---:|
| T-GCN, SZ-taxi, 15 min | RMSE | 4.081 | 3.916 [1], 3.933 [2] | 5.260 |
| | MAE | 2.736 | 2.706 [1] | 3.317 |
| | accuracy | 0.716 | 0.731 [1] | |
| STGCN (Chebyshev), PeMSD7-M, 15 min | RMSE | 4.127 | 4.04 [3] | 4.620 |
| | MAE | 2.310 | 2.25 [3] | 2.468 |
| | MAPE | 5.69 % | 5.26 % [3] | |
| GSNet, Chicago, 1 h | RMSE | 11.170 | 10.599 [4], 11.373 [5] | |
| | Recall | 19.68 % | 20.69 % [4], 19.92 % [5] | |
| | MAP | 0.0736 | 0.0822 [5] | |

**Reading the results.** The code works: T-GCN and STGCN clearly beat the naive forecast. None of the three
reaches its paper's numbers exactly.

* **T-GCN is 4 % worse in RMSE.** It ran 600 of the 3,000 upstream epochs, to save time. The error was still
  falling slowly, so part of the gap is the shorter training. The upstream PyTorch README also says that this
  version is slightly worse than the TensorFlow one behind the paper. The paper's code reports the epoch with
  the lowest *test* error, which is optimistic. Here the last and the best epoch are the same.
* **STGCN is 2–3 % worse in RMSE and MAE and 8 % worse in MAPE.** It used the full upstream budget and stopped after 70 epochs (best: 60).
  The port differs from the paper: a 70/15/15 split instead of 34/5/5 days, dropout, other layer sizes and
  another optimiser. The test periods are therefore not the same.
* **GSNet lies between the two published values in RMSE** and is below both in recall, and below [5] in MAP. It used the full
  budget and stopped after 21 epochs (best: 11). One seed was run.

**Sources of the published numbers.** The paper sites could not be opened from the machine used, so only [3]
was read directly. The others are quoted from web search excerpts of the papers and should be checked against
the originals before they are cited in the report.

1. T-GCN row for SZ-taxi as printed in the STTGCN paper, arXiv 2103.06126. Paper: Zhao et al., IEEE T-ITS
   21(9), 2020, arXiv 1811.05320.
2. T-GCN row in the A3T-GCN paper, arXiv 2006.11583.
3. Yu et al., IJCAI 2018, Table 1, as printed in the authors' README (`stgcn/upstream_tf1/README.md`).
4. Wang et al., AAAI 2021, Table 2. The excerpt did not show the row label clearly.
5. GSNet row in the C-ViT paper, arXiv 2209.11180.

The GSNet data are pickle files from the internet. A pickle can run code when it is opened, so
`benchmarks.py` opens them with an unpickler that accepts numpy arrays only (tested). The windows are cut out
when needed instead of all at once, and equal those of the upstream loader (tested).

## 6. Results on the Chicago data

Test PR-AUC for 2025, mean of the three rolling folds in brackets:

| Model | any 1 h | any 3 h | injury 1 h | injury 3 h |
|---|---:|---:|---:|---:|
| prior | 0.3826 (0.3869) | 0.6958 (0.7045) | 0.0865 (0.0829) | 0.2296 (0.2217) |
| district_rate | 0.4707 (0.4789) | 0.7730 (0.7834) | 0.1133 (0.1086) | 0.2915 (0.2803) |
| historical_rate | 0.6161 (0.6146) | 0.8918 (0.8933) | 0.1512 (0.1437) | 0.3734 (0.3590) |
| logistic_regression | 0.6155 (0.6124) | 0.8876 (0.8885) | 0.1556 (0.1494) | 0.3740 (0.3609) |
| xgboost | 0.6308 (0.6255) | 0.8988 (0.8980) | 0.1623 (0.1550) | 0.3889 (0.3729) |
| lstm | 0.6285 (0.6227) | 0.8981 (0.8972) | 0.1604 (0.1538) | 0.3866 (0.3712) |
| tgcn | 0.6302 (0.6243) | 0.8987 (0.8979) | 0.1627 (0.1536) | 0.3887 (0.3710) |
| stgcn | 0.6322 (0.6266) | 0.8989 (0.8977) | 0.1632 (0.1542) | 0.3881 (0.3703) |

* **No deep model beats XGBoost by the 0.02 PR-AUC of the selection rule.** The largest gap is +0.0014 (STGCN, any
  crash, 1 h). T-GCN cannot be told apart from XGBoost; the LSTM is 0.0007 to 0.0023 below it.
* XGBoost and the deep models improve on `historical_rate` by 0.006 to 0.016. Logistic regression does not
  clearly improve on it.
* Time of day and the crash level of the last week are the most important features.

Budgets, search, significance, calibration, training times and limitations are in `doc/P6_P7_RESULTS.md`.

## 7. Tests

| File | What it proves |
|---|---|
| `test/test_models.py` | upstream files unmodified; every model learns, is calibrated, is reproducible and ignores later rows; windows are seamless at period boundaries; only graph models see neighbours; T-GCN equals upstream for one feature; SHAP values sum to the output |
| `test/test_models_benchmarks.py` | the unpickler refuses everything but numpy; GSNet windows equal the upstream loader; early stopping keeps the best weights |
| `test/test_harness_runner.py` | LSTM, T-GCN and STGCN run end to end with folds; the look-back rows are exactly the hours before each period, without labels; tuning never reads the test year |
| `test/test_harness_significance.py` | the bootstrap draws whole weeks, finds a clear difference and rarely reports a false one; reliability table |

## 8. Limitations and open points

* The reproduction checks cover one horizon and one seed per model, and T-GCN ran a fifth of its epochs.
* `y_any_h24` is positive in 99.95 % of rows. The 24-hour horizon is skipped for all learned models.
* Rolling folds use the same hyperparameters as the main run. XGBoost is tuned on 2024, and 2024 is also the
  validation year of the third fold, so that fold is slightly optimistic.
* The bootstrap interval is slightly too narrow when there are few weeks (see `significance.py`).
* Selection, stored models and how each model works: [`selection_layer.md`](selection_layer.md).
