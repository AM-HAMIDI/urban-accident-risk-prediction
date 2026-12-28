"""Writes a small invented dataset, enough to start the API without a download. Only for the smoke test of the images.

    python test/demo_data.py DIRECTORY        (must be empty; becomes DATASET_DIR of docker compose)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from accident_risk.common import iso, load_config, utcnow, write_json
from accident_risk.features import WEATHER_VARS, load_district_roads


def main(root: Path) -> None:
    if any(f.name != ".gitkeep" for f in root.iterdir()):
        sys.exit(f"{root} is not empty")
    clean = root / "clean"
    for d in ("clean", "raw", "archive"):
        (root / d).mkdir()
    ids = sorted(load_district_roads(load_config())["district"])
    n, rng = len(ids), np.random.default_rng(0)
    x, y = -87.9 + 0.05 * (np.arange(n) % 5), 41.65 + 0.05 * (np.arange(n) // 5)
    pd.DataFrame({"district": np.array(ids, "int16"), "centroid_lat": y + 0.025, "centroid_lon": x + 0.025,
                  "geometry": [shapely.to_wkb(shapely.box(a, b, a + 0.05, b + 0.05)) for a, b in zip(x, y)]}
                 ).to_parquet(clean / "districts.parquet")
    pairs = [(a, b) for a, b in zip(ids, ids[1:])]
    pd.DataFrame(pairs + [(b, a) for a, b in pairs], columns=["district", "neighbour"]
                 ).to_parquet(clean / "district_adjacency.parquet")
    end = pd.Timestamp(utcnow()).floor("h")
    t = pd.date_range(end - pd.Timedelta(days=60), end, freq="h")
    k = rng.integers(0, len(t) * n, 8 * len(t))
    pd.DataFrame({"hour_utc": t[k // n], "district": np.array(ids)[k % n], "injury_crash": rng.integers(0, 2, len(k))}
                 ).to_parquet(clean / "crashes.parquet")
    pd.DataFrame({"district": np.tile(np.array(ids, "int16"), len(t)), "hour_utc": np.repeat(t, n),
                  **{v: 0.0 for v in WEATHER_VARS}, "was_imputed": 0}).to_parquet(clean / "weather_district_hour.parquet")
    for f in ("beats", "community_areas"):
        pd.DataFrame().to_parquet(clean / f"{f}.parquet")
    st = {"version": 1, "upstream_version": "demo", "last_check": iso(utcnow()), "status": "ok"}
    write_json(root / "state.json", {"sources": {s: st for s in ("boundaries", "crashes", "weather")}})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
