"""Shared helpers: configuration, paths, HTTP with retries, manifests and checksums."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml

LOG = logging.getLogger("accident_risk")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); never overrides variables already set."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Paths:
    root: Path
    raw: Path
    clean: Path
    archive: Path
    state: Path
    reports: Path
    figures: Path
    features: Path
    harness: Path
    selection: Path
    trained_models: Path

    def raw_dir(self, source: str) -> Path:
        return self.raw / source

    def ensure(self) -> None:
        for p in (self.raw, self.clean, self.archive, self.reports, self.figures):
            p.mkdir(parents=True, exist_ok=True)


class Config(dict):
    """The parsed config.yaml plus resolved paths."""

    @property
    def paths(self) -> Paths:
        base = Path(self["_base"])
        p = self["paths"]
        return Paths(
            root=base / p["data_root"],
            raw=base / p["raw"],
            clean=base / p["clean"],
            archive=base / p["archive"],
            state=base / p["state"],
            reports=base / p["reports"],
            figures=base / p["figures"],
            features=base / p.get("features", "dataset/features"),
            harness=base / p.get("harness", "reports/harness"),
            selection=base / p.get("selection", "reports/selection"),
            trained_models=base / p.get("trained_models", "trained_models"),
        )

    def source(self, name: str) -> dict:
        return self["sources"][name]


def load_config(path: str | Path | None = None, base: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as fh:
        cfg = Config(yaml.safe_load(fh))
    cfg["_base"] = str(Path(base) if base else PROJECT_ROOT)
    load_dotenv()
    return cfg


# --------------------------------------------------------------------------- time
def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(ts: datetime | None) -> str | None:
    return ts.astimezone(timezone.utc).isoformat(timespec="seconds") if ts else None


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------- files
def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text())


def file_entries(directory: Path) -> list[dict]:
    """Name, size and SHA-256 of every data file in a directory (manifest excluded)."""
    out = []
    for f in sorted(directory.rglob("*")):
        if f.is_file() and f.name != "manifest.json" and not f.name.endswith(".tmp"):
            out.append({"file": str(f.relative_to(directory)), "bytes": f.stat().st_size, "sha256": sha256(f)})
    return out


# --------------------------------------------------------------------------- http
class Http:
    """requests.Session with retries and exponential back-off."""

    def __init__(self, retries: int = 5, timeout: float = 600, headers: dict | None = None):
        self.retries = retries
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "accident-risk-dataset/0.1 (research)"
        if headers:
            self.session.headers.update(headers)

    def get(self, url: str, params: dict | None = None, stream: bool = False) -> requests.Response:
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout, stream=stream)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:200]}", response=r)
                r.raise_for_status()
                return r
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise
                last = exc
                wait = min(2 ** attempt * 5, 120)
                if status == 429:                    # limits are counted per minute (Open-Meteo, Socrata)
                    wait = max(wait, 61)
                LOG.warning("GET %s failed (%s); retry %d/%d in %ss", url, exc, attempt + 1, self.retries, wait)
                time.sleep(wait)
        raise RuntimeError(f"GET {url} failed after {self.retries} attempts") from last

    def download(self, url: str, dest: Path, params: dict | None = None) -> Path:
        """Stream a (large) file to disk atomically. A connection that breaks on the way starts the file again."""
        for attempt in range(self.retries):
            try:
                return self._stream(url, dest, params)
            except (requests.exceptions.ChunkedEncodingError, requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self.retries - 1:
                    raise
                LOG.warning("%s: connection lost (%s); starting again", dest.name, type(exc).__name__)
                time.sleep(5)

    def _stream(self, url: str, dest: Path, params: dict | None) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with self.get(url, params=params, stream=True) as r, open(tmp, "wb") as fh:
            done, next_log = 0, 100 << 20
            for block in r.iter_content(chunk_size=1 << 20):
                fh.write(block)
                done += len(block)
                if done >= next_log:
                    LOG.info("  %s: %d MB", dest.name, done >> 20)
                    next_log += 100 << 20
        tmp.replace(dest)
        return dest
