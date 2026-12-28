"""Phase 11: first download, daily job and the lock on the dataset. No network."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from accident_risk import cli, pipeline as pl, schedule as sc
from accident_risk.common import iso, load_config, utcnow, write_json

TZ = "America/Chicago"
NOW = datetime(2026, 3, 20, 18, 0, tzinfo=timezone.utc)                   # 13:00 in Chicago


@pytest.fixture
def cfg(tmp_path):
    c = load_config(base=tmp_path)
    c.paths.ensure()
    return c


def built(cfg, *sources, checked=NOW, status="ok"):
    for s in sources:
        for f in sc.CLEAN_OUTPUTS[s]:
            (cfg.paths.clean / f).touch()
    write_json(cfg.paths.state, {"sources": {s: {"version": 1, "last_check": iso(checked), "status": status} for s in sources}})


# --------------------------------------------------------------------------- first download
def test_prepare_builds_only_what_is_missing(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr(sc, "dataset_provider_pipeline", lambda cfg, s, visualize: calls.append(s))
    assert sc.prepare(cfg) == ["boundaries", "crashes", "weather"]
    built(cfg, "boundaries", "crashes")
    assert sc.prepare(cfg) == ["weather"]
    built(cfg, *sc.NEEDED)
    assert sc.prepare(cfg) == [] and len(calls) == 2


def test_an_interrupted_build_counts_as_missing(cfg):
    built(cfg, *sc.NEEDED)
    (cfg.paths.clean / "crashes.parquet").unlink()                         # state without file
    assert sc.missing_sources(cfg) == ["crashes"]
    built(cfg, "boundaries", "weather")
    (cfg.paths.clean / "crashes.parquet").touch()                          # file without state: never validated
    assert sc.missing_sources(cfg) == ["crashes"]


# --------------------------------------------------------------------------- time of the next run
@pytest.mark.parametrize("now, expected", [
    ("2026-03-20 09:59Z", "2026-03-20T05:00-05:00"),                       # 04:59 in Chicago: today
    ("2026-03-20 10:00Z", "2026-03-21T05:00-05:00"),                       # exactly 05:00: tomorrow, not again
    ("2026-03-07 12:00Z", "2026-03-08T05:00-05:00"),                       # summer time starts in between
    ("2026-10-31 12:00Z", "2026-11-01T05:00-06:00")])                      # and ends
def test_next_run(now, expected):
    assert sc.next_run(pd.Timestamp(now), "05:00", TZ) == pd.Timestamp(expected)


def test_next_run_at_a_time_that_does_not_exist():
    assert sc.next_run(pd.Timestamp("2026-03-07 12:00Z"), "02:30", TZ) == pd.Timestamp("2026-03-08T03:00-05:00")


# --------------------------------------------------------------------------- one run
@pytest.mark.parametrize("result, ok", [
    ({"crashes": "updated to v2", "weather": "up to date (upstream x)"}, True),
    ({"crashes": "FAILED, kept v1: x", "weather": "updated to v2"}, False),
    ({"crashes": "version check failed: x"}, False)])
def test_run_once_tells_whether_it_worked(cfg, monkeypatch, result, ok):
    seen = {}
    monkeypatch.setattr(sc, "update", lambda cfg, sources, **kw: seen.update(kw, sources=sources) or result)
    assert sc.run_once(cfg) is ok
    assert seen == {"sources": ["crashes", "weather"], "ignore_period": True, "visualize": False}


def test_run_once_survives_an_error(cfg, monkeypatch):
    def broken(*a, **kw):
        raise OSError("disk full")
    monkeypatch.setattr(sc, "update", broken)
    assert sc.run_once(cfg) is False


def test_is_current(cfg):
    assert not sc.is_current(cfg, NOW)
    built(cfg, "crashes", "weather", checked=NOW - timedelta(hours=23))
    assert sc.is_current(cfg, NOW) and not sc.is_current(cfg, NOW + timedelta(hours=2))
    built(cfg, "crashes", "weather", status="update failed 2026-03-20: x")
    assert not sc.is_current(cfg, NOW)
    built(cfg, "crashes")
    assert not sc.is_current(cfg, NOW)                                     # weather was never checked


# --------------------------------------------------------------------------- the loop
class Stop(Exception):
    pass


def simulate(cfg, monkeypatch, results):
    """Run the loop with a clock that jumps; returns the local times of the updates."""
    clock, runs = [pd.Timestamp(NOW)], []

    def run(cfg):
        if len(runs) == len(results):
            raise Stop
        runs.append(clock[0].tz_convert(TZ).strftime("%d %H:%M"))
        return results[len(runs) - 1]

    def sleep(s):
        assert 0 < s <= sc.SLEEP_S
        clock[0] += pd.Timedelta(seconds=s)
    monkeypatch.setattr(sc, "run_once", run)
    with pytest.raises(Stop):
        sc.run_forever(cfg, now=lambda: clock[0], sleep=sleep)
    return runs


def test_loop_updates_at_the_start_when_overdue_then_daily(cfg, monkeypatch):
    assert simulate(cfg, monkeypatch, [True, True, True]) == ["20 13:00", "21 05:00", "22 05:00"]


def test_loop_does_not_download_again_at_a_restart(cfg, monkeypatch):
    built(cfg, "crashes", "weather", checked=NOW - timedelta(hours=8))
    assert simulate(cfg, monkeypatch, [True]) == ["21 05:00"]


def test_loop_retries_after_a_failure(cfg, monkeypatch):
    assert simulate(cfg, monkeypatch, [False, False, True, True]) == ["20 13:00", "20 14:00", "20 15:00", "21 05:00"]


# --------------------------------------------------------------------------- commands and lock
def test_commands(cfg, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda path: cfg)
    assert cli.main(["schedule", "--check"]) == 1
    built(cfg, *sc.NEEDED, checked=utcnow())
    assert cli.main(["schedule", "--check"]) == 0 and cli.main(["prepare"]) == 0
    monkeypatch.setattr(sc, "run_once", lambda cfg: False)
    assert cli.main(["schedule", "--once"]) == 1


def test_second_update_is_refused_while_one_runs(cfg):
    pytest.importorskip("fcntl")
    inner = pl._one_at_a_time(lambda cfg: "ran")

    @pl._one_at_a_time
    def outer(cfg):
        with pytest.raises(RuntimeError, match="another accident-risk command"):
            inner(cfg)
        return "outer"
    assert outer(cfg) == "outer" and inner(cfg) == "ran"                   # and it is free again afterwards


def test_update_without_figures(cfg, monkeypatch):
    """The container has no plotting library: an update of the job must not import one."""
    import accident_risk.visualize as viz
    monkeypatch.setattr(viz, "make_report", lambda cfg: pytest.fail("figures were drawn"))

    class Fake:
        def __init__(self, cfg): pass
        def remote_version(self): return "2"
    monkeypatch.setitem(pl.SOURCES, "weather", Fake)

    def build(cfg, name, raw, clean, **kw):
        from accident_risk.quality import QualityLog
        raw.mkdir(parents=True), clean.mkdir(parents=True)
        pd.DataFrame({"x": [1]}).to_parquet(clean / "weather_district_hour.parquet")
        return {"upstream_version": "2", "fetched_at": iso(utcnow())}, [QualityLog("weather")]
    monkeypatch.setattr(pl, "build_source", build)
    assert pl.update(cfg, ["weather"], ignore_period=True, visualize=False) == {"weather": "updated to v1"}
