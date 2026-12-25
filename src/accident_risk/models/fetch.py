"""Pinned upstream sources: every model directory has a ``SOURCE.json`` naming the repository, the
commit, the licence and the git blob hash of each file copied from it.

    accident-risk models verify            every file present and byte-identical to upstream
    accident-risk models fetch [-m NAME]   download missing files (GSNet code, benchmark data)

A blob hash is the hash git itself uses, so it can be compared with the upstream repository.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent


def model_dirs() -> list[Path]:
    return sorted(p.parent for p in MODELS_DIR.glob("*/SOURCE.json") if not p.parent.name.startswith("_"))


def load_manifest(model: str) -> dict:
    return json.loads((MODELS_DIR / model / "SOURCE.json").read_text())


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def source_dir(model: str, src: dict, root: Path) -> Path:
    """Code lives next to the adapter; benchmark data under the git-ignored ``dataset/reference``."""
    if src["kind"] == "data":
        return root / "dataset" / "reference" / model
    return MODELS_DIR / model / src["dest"]


def _download(url: str, attempts: int = 5) -> bytes:
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503) or i == attempts - 1:
                raise
            time.sleep(min(int(exc.headers.get("Retry-After") or 5 * 2 ** i), 60))
    raise AssertionError("unreachable")


def check(model: str, root: Path) -> list[dict]:
    rows = []
    for src in load_manifest(model)["sources"]:
        base = source_dir(model, src, root)
        for f, sha in src["files"].items():
            p = base / f
            state = "missing" if not p.exists() else "ok" if blob_sha(p.read_bytes()) == sha else "modified"
            rows.append({"model": model, "kind": src["kind"], "committed": src["committed"], "file": f, "state": state})
    return rows


def fetch(model: str, root: Path, kinds: tuple[str, ...] = ("code", "data")) -> list[str]:
    """Download missing files; a file that does not match its pinned hash is never written."""
    done = []
    for src in load_manifest(model)["sources"]:
        if src["kind"] not in kinds:
            continue
        base = source_dir(model, src, root)
        for f, sha in src["files"].items():
            p = base / f
            if p.exists():
                continue
            url = "https://raw.githubusercontent.com/{}/{}/{}".format(
                src["repo"], src["commit"], urllib.parse.quote(src.get("strip", "") + f))
            data = _download(url)
            if blob_sha(data) != sha:
                raise ValueError(f"{url}: content does not match the pinned hash {sha}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            done.append(str(p))
    return done
