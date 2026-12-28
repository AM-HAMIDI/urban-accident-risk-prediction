"""Tests for the updater and archive manager (Phase 3) using a fake in-memory source.

No network: the fake source's upstream version is a variable the test changes.
"""
import os
import time
import zipfile
from datetime import datetime, timedelta

import pandas as pd
import pytest

from accident_risk import pipeline as pl
from accident_risk.common import load_config, read_json
from accident_risk.validate import Check

UPSTREAM = {"version": "2026-01-01T00:00:00+00:00", "value": 1, "fail_checks": False}


class FakeSource:
    name = "fake"

    def __init__(self, cfg):
        self.cfg = cfg

    def remote_version(self):
        return UPSTREAM["version"]

    def fetch(self, dest, previous=None, force=False):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "data.csv").write_text(f"x\n{UPSTREAM['value']}\n")
        m = {"source": "fake", "upstream_version": UPSTREAM["version"],
             "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"), "files": []}
        (dest / "manifest.json").write_text(__import__("json").dumps(m))
        return m


def fake_clean(cfg, name, raw, out):
    pd.read_csv(raw / "data.csv").to_parquet(out / "fake.parquet")
    return []


def fake_checks(cfg, name, clean=None):
    return [Check("fake", "always", not UPSTREAM["fail_checks"], "forced failure")]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    UPSTREAM.update(version="2026-01-01T00:00:00+00:00", value=1, fail_checks=False)
    c = load_config(base=tmp_path)
    c["sources"] = {"fake": {"update_period_days": 1}}
    c["archive"] = {"include_raw": True, "outdated_after_days": 30, "keep_min_per_source": 1, "max_per_source": 3}
    monkeypatch.setattr(pl, "ORDER", ["fake"])
    monkeypatch.setitem(pl.SOURCES, "fake", FakeSource)
    monkeypatch.setitem(pl.CLEAN_OUTPUTS, "fake", ["fake.parquet"])
    monkeypatch.setattr(pl, "clean_source", fake_clean)
    monkeypatch.setattr(pl, "run_checks", fake_checks)
    monkeypatch.setattr(pl, "write_reports", lambda logs, out: None)
    import accident_risk.visualize as viz
    monkeypatch.setattr(viz, "make_report", lambda cfg: None)
    pl.dataset_provider_pipeline(c, visualize=False)
    return c


def _value(cfg):
    return int(pd.read_parquet(cfg.paths.clean / "fake.parquet")["x"].iloc[0])


def test_build_creates_version_1_and_manifest(cfg):
    assert pl.load_state(cfg)["sources"]["fake"]["version"] == 1
    m = read_json(cfg.paths.clean / "manifest.json")["sources"]["fake"]
    assert m["version"] == 1 and m["files"][0]["rows"] == 1


def test_update_not_due_within_period(cfg):
    res = pl.update(cfg)
    assert res["fake"].startswith("not due")


def test_update_up_to_date_does_nothing(cfg):
    res = pl.update(cfg, ignore_period=True)
    assert res["fake"].startswith("up to date")
    assert not list(cfg.paths.archive.glob("*.zip"))


def test_check_only_reports_without_changing(cfg):
    UPSTREAM.update(version="2026-02-01T00:00:00+00:00", value=2)
    res = pl.update(cfg, check_only=True, ignore_period=True)
    assert "UPDATE AVAILABLE" in res["fake"]
    assert _value(cfg) == 1 and pl.load_state(cfg)["sources"]["fake"]["version"] == 1


def test_newer_upstream_archives_previous_and_swaps_in(cfg):
    UPSTREAM.update(version="2026-02-01T00:00:00+00:00", value=2)
    res = pl.update(cfg, ignore_period=True)
    assert res["fake"].startswith("updated to v2")
    assert _value(cfg) == 2
    zips = list(cfg.paths.archive.glob("fake_*_v1.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0]) as z:
        names = z.namelist()
        assert {"state.json", "clean/fake.parquet", "raw/data.csv"} <= set(names)
        assert z.read("raw/data.csv").decode().strip().endswith("1")
    assert read_json(cfg.paths.clean / "manifest.json")["sources"]["fake"]["version"] == 2


def test_failed_validation_keeps_current_version(cfg):
    UPSTREAM.update(version="2026-02-01T00:00:00+00:00", value=2, fail_checks=True)
    res = pl.update(cfg, ignore_period=True)
    assert res["fake"].startswith("FAILED")
    assert _value(cfg) == 1
    assert pl.load_state(cfg)["sources"]["fake"]["version"] == 1
    assert not list(cfg.paths.archive.glob("*.zip"))
    assert not any(p.name.startswith(".staging") for p in cfg.paths.clean.iterdir())


def test_an_old_failure_is_forgotten_when_the_data_are_current(cfg):
    """Otherwise the health check of the updater container reports it until the source changes."""
    UPSTREAM.update(fail_checks=True)
    assert pl.update(cfg, force=True)["fake"].startswith("FAILED")
    assert pl.load_state(cfg)["sources"]["fake"]["status"].startswith("update failed")
    assert pl.update(cfg, ignore_period=True)["fake"].startswith("up to date")
    assert pl.load_state(cfg)["sources"]["fake"]["status"] == "ok"


def test_restore_brings_back_archived_version(cfg):
    UPSTREAM.update(version="2026-02-01T00:00:00+00:00", value=2)
    pl.update(cfg, ignore_period=True)
    z = next(cfg.paths.archive.glob("fake_*_v1.zip"))
    pl.restore_archive(cfg, z)
    assert _value(cfg) == 1
    assert pl.load_state(cfg)["sources"]["fake"]["version"] == 1
    assert list(cfg.paths.archive.glob("fake_*_v2.zip"))  # the replaced version was archived first


def _make_archives(cfg, versions_age_days):
    cfg.paths.archive.mkdir(parents=True, exist_ok=True)
    for v, age in versions_age_days:
        p = cfg.paths.archive / f"fake_20260101_v{v}.zip"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("state.json", "{}")
        t = time.time() - age * 86400
        os.utime(p, (t, t))


def test_prune_removes_outdated_but_keeps_newest(cfg):
    _make_archives(cfg, [(1, 90), (2, 60), (3, 45)])  # all older than 30 days
    removed = pl.prune_archives(cfg)
    assert sorted(p.name for p in removed) == ["fake_20260101_v1.zip", "fake_20260101_v2.zip"]
    assert [p.name for p in cfg.paths.archive.glob("*.zip")] == ["fake_20260101_v3.zip"]


def test_prune_enforces_max_per_source(cfg):
    _make_archives(cfg, [(v, 1) for v in range(1, 6)])  # recent, but 5 > max_per_source=3
    removed = pl.prune_archives(cfg)
    assert sorted(p.name for p in removed) == ["fake_20260101_v1.zip", "fake_20260101_v2.zip"]


def test_prune_dry_run_deletes_nothing(cfg):
    _make_archives(cfg, [(1, 90), (2, 1)])
    removed = pl.prune_archives(cfg, dry_run=True)
    assert len(removed) == 1 and len(list(cfg.paths.archive.glob("*.zip"))) == 2


def test_archive_name_format():
    assert pl.archive_name("crashes", datetime(2026, 11, 4), 3) == "crashes_20261104_v3.zip"


def test_due_logic(cfg):
    st = {"last_check": (datetime.now().astimezone() - timedelta(days=2)).isoformat()}
    assert pl._is_due(cfg, st, "fake", datetime.now().astimezone())
    st = {"last_check": datetime.now().astimezone().isoformat()}
    assert not pl._is_due(cfg, st, "fake", datetime.now().astimezone())
