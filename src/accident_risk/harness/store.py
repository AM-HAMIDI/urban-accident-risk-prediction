"""Store a fitted model and load it again.

A stored model is a directory:

    <file written by the adapter>   the weights in the library's own format (never a pickle)
    card.json                       everything else a caller needs: ordered feature list, parameters, F1 threshold,
                                    frozen risk-level cuts, scores, the feature table it was trained on, file hashes

``load_model`` compares the hashes first, so a damaged or exchanged file is refused.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..common import iso, read_json, sha256, utcnow, write_json
from .adapters import ModelAdapter, make_adapter
from .evaluate import LEVELS, assign_levels

CARD = "card.json"


def save_model(directory: Path, adapter: ModelAdapter, card: dict) -> dict:
    """``card`` must contain ``threshold`` and ``risk_cuts``; the rest of it is stored as given."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = adapter.save(directory)
    files = {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)}
             for f in sorted(directory.iterdir()) if f.is_file() and f.name != CARD and f.suffix != ".tmp"}
    card = {**card, "model": adapter.name, "features": adapter.features, "params": adapter.params, "state": state,
            "files": files, "stored_at": iso(utcnow())}
    write_json(directory / CARD, card)
    return card


class StoredModel:
    """A loaded model with its frozen threshold and risk-level cuts."""

    def __init__(self, adapter: ModelAdapter, card: dict):
        self.adapter, self.card = adapter, card
        self.features = card["features"]
        self.cuts = [card["risk_cuts"][k] for k in LEVELS[1:]]

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Columns ``p`` (risk score), ``level`` (Low ... Critical) and ``alert`` (p at or above the F1 threshold).
        Values may be missing, columns may not."""
        missing = [c for c in self.features if c not in X]
        if missing:
            hint = "; this model reads rows prepared by features.live_features" if self.card.get("live") else ""
            raise KeyError(f"missing feature columns: {missing}{hint}")
        p = self.adapter.predict_proba(X)
        return pd.DataFrame({"p": p, "level": np.array(LEVELS)[assign_levels(p, self.cuts)],
                             "alert": p >= self.card["threshold"]}, index=X.index)


def load_model(directory: Path) -> StoredModel:
    directory = Path(directory)
    card = read_json(directory / CARD)
    if card is None:
        raise FileNotFoundError(f"no stored model in {directory}")
    for name, f in card["files"].items():
        if not (directory / name).exists() or sha256(directory / name) != f["sha256"]:
            raise ValueError(f"{directory / name} is missing or does not match the hash in {CARD}")
    adapter = make_adapter(card["model"], card["features"], **card["params"]).restore(directory, card["state"])
    return StoredModel(adapter, card)
