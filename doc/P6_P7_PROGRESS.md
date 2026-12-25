# P6 / P7 progress

Working file for the branch `models-deep`. Updated with every push.

## Blocked: the Chicago data

The cloud machine that ran this work (2026-12-25, UTC) may not reach the data hosts. Its network
settings refuse them (HTTP 403 from the proxy):

- `data.cityofchicago.org` (crashes, boundaries, traffic, taxi)
- `overpass-api.de` (roads)
- `archive-api.open-meteo.com` (weather)

`dataset/` is not in the repository, so the feature table could not be rebuilt and **no learned model
has been run on Chicago data**. No data was simulated in its place. 

**What to do.** Allow the three hosts in the network settings of the cloud environment and start the routine
again, or run this on a machine with open internet. `download.pytorch.org` was blocked as well; torch 2.16.0
came from PyPI instead (same release).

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

The runs in `reports/harness/` are the three reference models on the table of 2026-11-27. Upstream data may
have changed since, so step 2 replaces them.

## Status

- done: environment, tests, report code, docs (draft)
- running: reproduction checks on the papers' own data (T-GCN, STGCN, GSNet)
- blocked: everything that needs the Chicago table
