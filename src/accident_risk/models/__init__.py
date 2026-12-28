"""The learned models: one directory per model.

    <model>/SOURCE.json   repository, commit, licence and git hash of every upstream file
    <model>/upstream/     the authors' code, unmodified
    <model>/adapter.py    the only code we write: connects the model to the harness

``_template/`` is the starting point for a new model. Shared code: ``upstream.py`` imports
unmodified upstream packages, ``sequence.py`` builds look-back windows and trains the deep models.
"""
from __future__ import annotations

import importlib

ADAPTERS = ("logistic_regression", "xgboost", "lstm", "tgcn", "stgcn")   # gsnet: benchmark only


def load_adapters(names: tuple[str, ...] = ADAPTERS) -> None:
    """Import adapter modules, which registers them. Imported lazily because torch is slow to load."""
    for name in names:
        importlib.import_module(f"{__name__}.{name}.adapter")
