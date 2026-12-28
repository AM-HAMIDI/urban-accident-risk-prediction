"""Import modules from an unmodified upstream repository.

Research repositories use top-level package names such as ``utils`` or ``model``, which clash with each
other. The import therefore runs with the repository root first on ``sys.path``, and those names are
removed from ``sys.modules`` afterwards; the returned modules keep working.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

MODELS_DIR = Path(__file__).resolve().parent


def import_upstream(model: str, *modules: str, dest: str = "upstream") -> list[ModuleType]:
    root = MODELS_DIR / model / dest
    if not root.exists():
        raise FileNotFoundError(f"{root} is missing: run `accident-risk models fetch -m {model}`")
    own = {p.stem if p.is_file() else p.name for p in root.iterdir() if p.is_dir() or p.suffix == ".py"}

    def pop() -> dict[str, ModuleType]:
        return {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in own}

    saved, path = pop(), list(sys.path)
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        return [importlib.import_module(m) for m in modules]
    finally:
        pop()
        sys.modules.update(saved)
        sys.path[:] = path
