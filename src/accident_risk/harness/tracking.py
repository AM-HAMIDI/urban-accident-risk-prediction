"""Experiment tracking.

Every run always writes a local directory ``reports/harness/runs/<run_id>/`` (params, metrics,
tables, PR curve, summary) so results are readable without any server. When
``harness.tracking.mlflow`` is true and MLflow is importable, the same params, metrics and files
are also logged to MLflow (sqlite store in ``mlruns/``; browse with
``mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db``).
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import pandas as pd

from ..common import LOG, Config, utcnow, write_json


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, f"{key}_"))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


class RunLogger:
    def __init__(self, cfg: Config, run_name: str, params: dict, tags: dict | None = None,
                 use_mlflow: bool | None = None, directory: Path | None = None):
        """``directory`` replaces the default run directory, e.g. for entries that are not harness runs."""
        t = cfg["harness"].get("tracking", {})
        self.run_id = f"{utcnow():%Y%m%dT%H%M%S%f}_{re.sub(r'[^A-Za-z0-9_.-]', '_', run_name)}"
        self.dir = directory or cfg.paths.harness / "runs" / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.params, self.metrics = dict(params), {}
        write_json(self.dir / "params.json", self.params)
        self.mlflow = None
        if t.get("mlflow", False) if use_mlflow is None else use_mlflow:
            try:
                self._start_mlflow(cfg, t, run_name, tags or {})
            except Exception as exc:  # noqa: BLE001 – tracking must never break an experiment
                LOG.warning("MLflow unavailable (%s); logging locally only", exc)
                self.mlflow = None

    def _start_mlflow(self, cfg: Config, t: dict, run_name: str, tags: dict) -> None:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        base = Path(cfg["_base"])
        uri = t.get("uri", "sqlite:///mlruns/mlflow.db")
        if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
            db = base / uri[len("sqlite:///"):]
            db.parent.mkdir(parents=True, exist_ok=True)
            uri = f"sqlite:///{db}"
        artifacts = (base / t.get("artifacts", "mlruns/artifacts")).resolve()
        mlflow.set_tracking_uri(uri)
        name = t.get("experiment", "accident-risk")
        exp = mlflow.get_experiment_by_name(name)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
        self.mlflow = mlflow
        self.mlflow_run = mlflow.start_run(experiment_id=exp_id, run_name=run_name, tags=tags)
        mlflow.log_params({k: str(v)[:500] for k, v in self.params.items()})

    # ------------------------------------------------------------------ logging
    def log_metrics(self, metrics: dict, prefix: str = "") -> None:
        flat = {k: v for k, v in _flat(metrics, prefix).items() if not math.isnan(v)}
        self.metrics.update(flat)
        if self.mlflow:
            self.mlflow.log_metrics({re.sub(r"[^A-Za-z0-9_./ -]", "_", k): v for k, v in flat.items()})

    def log_table(self, name: str, df: pd.DataFrame) -> Path:
        p = self.dir / f"{name}.csv"
        df.to_csv(p, index=False)
        self._artifact(p)
        return p

    def log_json(self, name: str, obj) -> Path:
        p = self.dir / f"{name}.json"
        p.write_text(json.dumps(obj, indent=2, default=str))
        self._artifact(p)
        return p

    def log_file(self, path: Path) -> None:
        self._artifact(path)

    def _artifact(self, p: Path) -> None:
        if self.mlflow:
            self.mlflow.log_artifact(str(p))

    def finish(self, summary: dict, status: str = "FINISHED") -> dict:
        summary = {"run_id": self.run_id, "params": self.params, "metrics": self.metrics, **summary}
        write_json(self.dir / "summary.json", summary)
        if self.mlflow:
            self.mlflow.log_artifact(str(self.dir / "summary.json"))
            self.mlflow.end_run(status=status)
        return summary
