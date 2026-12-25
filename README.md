# Prepared feature table

Input of the test harness on branch `models-deep`, built by `accident-risk build` and
`accident-risk features` (feature version 2, 2026-11-26). This branch holds data only and is not merged.

Sources: City of Chicago Data Portal (crashes, traffic tracker, taxi trips, boundaries),
OpenStreetMap contributors (roads, ODbL), Open-Meteo ERA5 archive (weather, CC BY 4.0).

    git fetch origin data-features && git archive origin/data-features dataset | tar x
