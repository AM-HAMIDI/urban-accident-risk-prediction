"""dataset_provider_pipeline (Phase 1-2) and the dataset updater / archive manager (Phase 3).

Layout under ``dataset/``::

    raw/<source>/...            raw snapshot + manifest.json   (Phase 1)
    clean/*.parquet             one clean version per source   (Phase 2)
    clean/manifest.json         version, upstream stamp, row counts, checksums per source
    archive/<source>_<YYYYMMDD>_v<N>.zip   previous versions   (Phase 3)
    state.json                  local version counter, last update check per source

Update flow for one source (``update``):
  due?  ->  remote_version() newer?  ->  fetch into staging  ->  clean staging  ->  validate
        ->  zip current version into archive/  ->  swap staging in  ->  version += 1
A staging version that fails validation is discarded; the current version stays untouched.
"""
from __future__ import annotations

import functools
import shutil
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

from .clean import CLEAN_OUTPUTS, clean_source
from .common import LOG, Config, file_entries, iso, parse_iso, read_json, sha256, utcnow, write_json
from .quality import write_reports
from .sources import ORDER, SOURCES
from .validate import Check, run_checks

DEPENDENTS = {"boundaries": ["crashes", "roads", "weather"]}  # re-built when boundaries change


class ValidationError(RuntimeError):
    def __init__(self, source: str, failures: list[Check]):
        self.failures = failures
        super().__init__(f"{source}: {len(failures)} validation checks failed: "
                         + "; ".join(f"{c.name} ({c.detail})" for c in failures))


def _one_at_a_time(fn):
    """Two processes that change ``dataset/`` together (the scheduled job and a command typed by hand) would share the
    staging directories. The second one stops with an error. The lock ends with the process, also after a crash."""
    @functools.wraps(fn)
    def locked(cfg: Config, *args, **kw):
        try:
            import fcntl
        except ImportError:                          # Windows: no lock
            return fn(cfg, *args, **kw)
        cfg.paths.root.mkdir(parents=True, exist_ok=True)
        with open(cfg.paths.root / ".lock", "a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("another accident-risk command is changing the dataset, try again later") from None
            return fn(cfg, *args, **kw)
    return locked


# --------------------------------------------------------------------------- state


def load_state(cfg: Config) -> dict:
    return read_json(cfg.paths.state, {"sources": {}})


def save_state(cfg: Config, state: dict) -> None:
    write_json(cfg.paths.state, state)


def _clean_manifest_entry(cfg: Config, source: str, clean_dir: Path, raw_manifest: dict, version: int,
                          rows: dict) -> dict:
    files = []
    for f in CLEAN_OUTPUTS[source]:
        p = clean_dir / f
        files.append({"file": f, "bytes": p.stat().st_size, "sha256": sha256(p), "rows": rows.get(f)})
    return {"version": version, "upstream_version": raw_manifest.get("upstream_version"),
            "fetched_at": raw_manifest.get("fetched_at"), "cleaned_at": iso(utcnow()), "files": files}


def _row_counts(clean_dir: Path, source: str) -> dict:
    import pyarrow.parquet as pq
    return {f: pq.ParquetFile(clean_dir / f).metadata.num_rows for f in CLEAN_OUTPUTS[source]}


def _write_clean_manifest(cfg: Config, source: str, entry: dict) -> None:
    path = cfg.paths.clean / "manifest.json"
    m = read_json(path, {"sources": {}})
    m["sources"][source] = entry
    m["updated_at"] = iso(utcnow())
    write_json(path, m)


# --------------------------------------------------------------------------- build one source


def build_source(cfg: Config, name: str, raw_dir: Path, clean_dir: Path, fetch: bool = True,
                 previous: Path | None = None, force: bool = False):
    """fetch (optional) -> clean -> validate.  Returns (raw manifest, quality logs)."""
    src = SOURCES[name](cfg)
    manifest = read_json(raw_dir / "manifest.json")
    if fetch or manifest is None:
        manifest = src.fetch(raw_dir, previous=previous, force=force)
    clean_dir.mkdir(parents=True, exist_ok=True)
    logs = clean_source(cfg, name, raw_dir, clean_dir)
    failures = [c for c in run_checks(cfg, name, clean_dir) if not c.ok]
    if failures:
        raise ValidationError(name, failures)
    return manifest, logs


@_one_at_a_time
def dataset_provider_pipeline(cfg: Config, sources: list[str] | None = None, fetch: bool = True,
                              force: bool = False, visualize: bool = True) -> dict:
    """Acquire (if needed), clean and validate every source in dependency order, then write the
    clean manifest, the quality report and the visual report."""
    paths = cfg.paths
    paths.ensure()
    state = load_state(cfg)
    sources = [s for s in ORDER if s in (sources or ORDER)]
    all_logs, results = [], {}
    for name in sources:
        raw = paths.raw_dir(name)
        already = (raw / "manifest.json").exists()
        manifest, logs = build_source(cfg, name, raw, paths.clean, fetch=fetch and (force or not already),
                                      force=force)
        st = state["sources"].setdefault(name, {"version": 0})
        if st.get("upstream_version") != manifest["upstream_version"] or not st["version"]:
            st["version"] += 1
        st.update(upstream_version=manifest["upstream_version"], fetched_at=manifest["fetched_at"],
                  cleaned_at=iso(utcnow()), last_check=st.get("last_check") or iso(utcnow()), status="ok")
        _write_clean_manifest(cfg, name, _clean_manifest_entry(cfg, name, paths.clean, manifest, st["version"],
                                                               _row_counts(paths.clean, name)))
        save_state(cfg, state)
        all_logs += logs
        results[name] = st["version"]
        LOG.info("%s: clean version v%d ready", name, st["version"])
    write_reports(all_logs, paths.reports)
    if visualize:
        from .visualize import make_report
        make_report(cfg)
    return results


# --------------------------------------------------------------------------- archive


def archive_name(source: str, snapshot_date: datetime, version: int) -> str:
    return f"{source}_{snapshot_date:%Y%m%d}_v{version}.zip"


def archive_source(cfg: Config, source: str, include_raw: bool | None = None) -> Path | None:
    """Zip the current raw + clean version of ``source`` into dataset/archive/."""
    paths = cfg.paths
    st = load_state(cfg)["sources"].get(source)
    clean_files = [paths.clean / f for f in CLEAN_OUTPUTS[source] if (paths.clean / f).exists()]
    raw = paths.raw_dir(source)
    if not st or (not clean_files and not raw.exists()):
        return None
    include_raw = cfg.get("archive", {}).get("include_raw", True) if include_raw is None else include_raw
    snap = parse_iso(st.get("fetched_at")) or utcnow()
    target = paths.archive / archive_name(source, snap, st["version"])
    paths.archive.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("state.json", __import__("json").dumps({"source": source, **st}, indent=2))
        for f in clean_files:
            # Parquet is already compressed: store it as is
            z.write(f, f"clean/{f.name}", compress_type=zipfile.ZIP_STORED)
        if include_raw and raw.exists():
            for f in sorted(raw.rglob("*")):
                if f.is_file() and not f.name.endswith(".tmp"):
                    z.write(f, f"raw/{f.relative_to(raw)}")
    tmp.replace(target)
    LOG.info("%s: archived v%d -> %s (%.1f MB)", source, st["version"], target.name, target.stat().st_size / 1e6)
    return target


def list_archives(cfg: Config) -> list[dict]:
    out = []
    for z in sorted(cfg.paths.archive.glob("*.zip")):
        try:
            name, date_s, ver = z.stem.rsplit("_", 2)
            out.append({"path": z, "source": name, "date": datetime.strptime(date_s, "%Y%m%d"),
                        "version": int(ver.lstrip("v")), "mtime": datetime.fromtimestamp(z.stat().st_mtime),
                        "mb": round(z.stat().st_size / 1e6, 1)})
        except ValueError:
            LOG.warning("ignoring unrecognised archive %s", z.name)
    return out


def prune_archives(cfg: Config, now: datetime | None = None, dry_run: bool = False) -> list[Path]:
    """Delete archives older than ``archive.outdated_after_days`` (by archive creation time),
    always keeping the newest ``keep_min_per_source`` per source, and at most
    ``max_per_source`` archives per source."""
    a = cfg.get("archive", {})
    days, keep_min = a.get("outdated_after_days", 90), a.get("keep_min_per_source", 1)
    max_per = a.get("max_per_source")
    now = now or datetime.now()
    removed = []
    by_source: dict[str, list[dict]] = {}
    for e in list_archives(cfg):
        by_source.setdefault(e["source"], []).append(e)
    for source, items in by_source.items():
        items.sort(key=lambda e: (e["version"], e["mtime"]), reverse=True)  # newest first
        for i, e in enumerate(items):
            too_old = now - e["mtime"] > timedelta(days=days)
            too_many = max_per is not None and i >= max_per
            if i >= keep_min and (too_old or too_many):
                removed.append(e["path"])
                LOG.info("archive: removing %s (%s)", e["path"].name, "outdated" if too_old else "over max_per_source")
                if not dry_run:
                    e["path"].unlink()
    return removed


@_one_at_a_time
def restore_archive(cfg: Config, zip_path: Path) -> str:
    """Make an archived version current again (the current one is archived first)."""
    with zipfile.ZipFile(zip_path) as z:
        meta = __import__("json").loads(z.read("state.json"))
        source = meta["source"]
        archive_source(cfg, source)
        raw = cfg.paths.raw_dir(source)
        has_raw = any(n.startswith("raw/") for n in z.namelist())
        if has_raw and raw.exists():
            shutil.rmtree(raw)
        for n in z.namelist():
            if n.startswith("clean/"):
                (cfg.paths.clean / Path(n).name).write_bytes(z.read(n))
            elif n.startswith("raw/"):
                dest = raw / n[4:]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(n))
    state = load_state(cfg)
    st = {k: v for k, v in meta.items() if k != "source"}
    st["status"] = f"restored from {zip_path.name}"
    state["sources"][source] = st
    save_state(cfg, state)
    raw_manifest = read_json(cfg.paths.raw_dir(source) / "manifest.json", {}) or {
        "upstream_version": st.get("upstream_version"), "fetched_at": st.get("fetched_at")}
    _write_clean_manifest(cfg, source, _clean_manifest_entry(cfg, source, cfg.paths.clean, raw_manifest,
                                                             st["version"], _row_counts(cfg.paths.clean, source)))
    return source


# --------------------------------------------------------------------------- update


def _is_due(cfg: Config, st: dict, source: str, now: datetime) -> bool:
    last = parse_iso(st.get("last_check"))
    period = timedelta(days=cfg.source(source).get("update_period_days", 1))
    return last is None or now - last >= period


def _swap_in(cfg: Config, source: str, staging_raw: Path, staging_clean: Path) -> None:
    raw = cfg.paths.raw_dir(source)
    if raw.exists():
        shutil.rmtree(raw)
    staging_raw.rename(raw)
    for f in CLEAN_OUTPUTS[source]:
        (staging_clean / f).replace(cfg.paths.clean / f)
    shutil.rmtree(staging_clean, ignore_errors=True)


@_one_at_a_time
def update(cfg: Config, sources: list[str] | None = None, force: bool = False, check_only: bool = False,
           ignore_period: bool = False, visualize: bool = True) -> dict:
    """Check upstream versions and rebuild the sources that changed.  Returns a per-source status."""
    paths = cfg.paths
    paths.ensure()
    state = load_state(cfg)
    now = utcnow()
    wanted = [s for s in ORDER if s in (sources or ORDER)]
    report, rebuilt, all_logs = {}, set(), []
    for name in wanted:
        st = state["sources"].get(name, {"version": 0})
        dep_changed = any(name in DEPENDENTS.get(d, []) for d in rebuilt)
        if not (force or ignore_period or dep_changed or _is_due(cfg, st, name, now)):
            nxt = parse_iso(st["last_check"]) + timedelta(days=cfg.source(name)["update_period_days"])
            report[name] = f"not due (next check after {nxt:%Y-%m-%d %H:%M} UTC)"
            continue
        src = SOURCES[name](cfg)
        try:
            remote = src.remote_version()
        except Exception as exc:  # noqa: BLE001
            report[name] = f"version check failed: {exc}"
            LOG.error("%s: version check failed: %s", name, exc)
            continue
        local = st.get("upstream_version")
        newer = local is None or str(remote) > str(local)
        state["sources"].setdefault(name, st)["last_check"] = iso(now)
        save_state(cfg, state)
        if check_only:
            report[name] = f"{'UPDATE AVAILABLE' if newer else 'up to date'} (local {local}, upstream {remote})"
            continue
        if not (newer or force or dep_changed):
            report[name] = f"up to date (upstream {remote})"
            if st.get("version"):                     # an earlier failure is over: the current version is the newest one
                st["status"] = "ok"
                save_state(cfg, state)
            continue
        why = "forced" if force else ("dependency changed" if dep_changed and not newer else f"upstream {local} -> {remote}")
        LOG.info("%s: updating (%s)", name, why)
        staging_raw = paths.raw / f".staging_{name}"
        staging_clean = paths.clean / f".staging_{name}"
        for p in (staging_raw, staging_clean):
            shutil.rmtree(p, ignore_errors=True)
        try:
            if dep_changed and not newer and not force and name == "crashes":
                # boundaries changed only: re-clean the current raw snapshot
                shutil.copytree(paths.raw_dir(name), staging_raw, copy_function=_link_or_copy)
                manifest, logs = build_source(cfg, name, staging_raw, staging_clean, fetch=False)
            else:
                manifest, logs = build_source(cfg, name, staging_raw, staging_clean, fetch=True,
                                              previous=paths.raw_dir(name) if paths.raw_dir(name).exists() else None,
                                              force=force)
        except Exception as exc:  # noqa: BLE001 – failed update keeps the current version
            LOG.error("%s: update rejected, current version kept: %s", name, exc)
            for p in (staging_raw, staging_clean):
                shutil.rmtree(p, ignore_errors=True)
            st["status"] = f"update failed {iso(now)}: {str(exc)[:300]}"
            save_state(cfg, state)
            report[name] = f"FAILED, kept v{st.get('version', 0)}: {exc}"
            continue
        archived = archive_source(cfg, name) if st.get("version") else None
        _swap_in(cfg, name, staging_raw, staging_clean)
        st.update(version=st.get("version", 0) + 1, upstream_version=manifest["upstream_version"],
                  fetched_at=manifest["fetched_at"], cleaned_at=iso(utcnow()), status="ok")
        state["sources"][name] = st
        save_state(cfg, state)
        _write_clean_manifest(cfg, name, _clean_manifest_entry(cfg, name, paths.clean, manifest, st["version"],
                                                               _row_counts(paths.clean, name)))
        all_logs += logs
        rebuilt.add(name)
        report[name] = f"updated to v{st['version']}" + (f" (previous archived as {archived.name})" if archived else "")
    removed = [] if check_only else prune_archives(cfg)
    if removed:
        report["archive"] = f"removed {len(removed)} outdated archives"
    if all_logs:
        write_reports(all_logs, paths.reports)
        if visualize:
            from .visualize import make_report
            make_report(cfg)
    return report


def _link_or_copy(src, dst):
    import os
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def status(cfg: Config, remote: bool = False) -> list[dict]:
    state = load_state(cfg)["sources"]
    rows = []
    for name in ORDER:
        st = state.get(name, {})
        row = {"source": name, "version": st.get("version", 0), "upstream_version": st.get("upstream_version"),
               "fetched_at": st.get("fetched_at"), "last_check": st.get("last_check"), "status": st.get("status", "-")}
        if remote:
            try:
                row["remote_version"] = SOURCES[name](cfg).remote_version()
            except Exception as exc:  # noqa: BLE001
                row["remote_version"] = f"error: {exc}"
        rows.append(row)
    return rows


__all__ = ["dataset_provider_pipeline", "update", "archive_source", "prune_archives", "restore_archive",
           "status", "list_archives", "file_entries"]
