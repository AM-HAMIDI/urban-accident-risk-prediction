# P6 / P7 progress

Working file for the branch `models-deep`. Updated with every push.

## Blocked: the Chicago data

The cloud machine that ran this work (2026-12-25, UTC) may not reach the data hosts. Its network
settings refuse them (HTTP 403 from the proxy):

- `data.cityofchicago.org` (crashes, boundaries, traffic, taxi)
- `overpass-api.de` (roads)
- `archive-api.open-meteo.com` (weather)

`dataset/` is not in the repository, so the feature table could not be rebuilt and **no learned model
has been run on Chicago data**. No data was simulated in its place. Either allow the three hosts in the
network settings of the environment, or run on a machine with open internet:

```bash
accident-risk build && accident-risk features
```

`download.pytorch.org` is blocked as well; torch 2.16.0 was installed from PyPI instead (same release).

## Status

- running: tests, reproduction checks on the papers' own data
- done: environment
