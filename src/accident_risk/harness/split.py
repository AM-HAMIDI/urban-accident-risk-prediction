"""Chronological splits.

Periods are given as inclusive local calendar dates (``config.yaml: harness.split``). A row at
hour ``t`` with horizon ``h`` has the target window ``[t, t+h)``; it belongs to a period only if
that whole window lies inside the period. This purges the last ``h-1`` hours of every period, so
there is a gap of ``h`` hours between periods and no target ever looks into the next period.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..common import Config

PERIOD_ORDER = ("train", "val", "test")


@dataclass(frozen=True)
class Split:
    name: str
    periods: dict  # period name -> (first local date, last local date), inclusive

    def bounds(self, tz: str) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
        """period -> (start UTC, end UTC exclusive)."""
        out = {}
        for p in PERIOD_ORDER:
            if p in self.periods:
                a, b = self.periods[p]
                start = pd.Timestamp(a).tz_localize(tz).tz_convert("UTC")
                end = (pd.Timestamp(b) + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
                out[p] = (start, end)
        return out

    def validate(self, tz: str) -> None:
        b = list(self.bounds(tz).items())
        for (pa, (sa, ea)), (pb, (sb, eb)) in zip(b, b[1:]):
            if not (sa < ea <= sb < eb):
                raise ValueError(f"split {self.name}: {pa} {sa}..{ea} must end before {pb} {sb}..{eb}")

    def masks(self, hour_utc: pd.Series, horizon: int, tz: str) -> dict[str, np.ndarray]:
        """Boolean row masks per period for a target horizon in hours."""
        self.validate(tz)
        h = pd.Timedelta(hours=horizon)
        return {p: ((hour_utc >= s) & (hour_utc + h <= e)).to_numpy() for p, (s, e) in self.bounds(tz).items()}


def main_split(cfg: Config) -> Split:
    return Split("main", {k: tuple(v) for k, v in cfg["harness"]["split"].items()})


def rolling_folds(cfg: Config) -> list[Split]:
    return [Split(f"fold{i}", {k: tuple(v) for k, v in f.items()})
            for i, f in enumerate(cfg["harness"]["rolling_folds"], 1)]
