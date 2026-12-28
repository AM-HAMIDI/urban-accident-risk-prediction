"""Phase 11: keeps the data of the running API fresh.

    accident-risk prepare             download what the API needs and does not have yet
    accident-risk schedule            update once a day (config.yaml: schedule), until stopped
    accident-risk schedule --once     one update now, for cron or another scheduler
    accident-risk schedule --check    exit code 1 when the last good check is too old (health check of the container)

The API reads a changed file again by itself, so nothing has to be restarted. Only crashes and weather are updated: the
live models use no other source that changes.
"""
from __future__ import annotations

import time

import pandas as pd

from .clean import CLEAN_OUTPUTS
from .common import LOG, Config, parse_iso, utcnow
from .pipeline import dataset_provider_pipeline, load_state, update

NEEDED = ("boundaries", "crashes", "weather")        # sources of the API; the rest is in trained_models/live_static
SLEEP_S = 600                                        # short naps, so that a suspended computer wakes up in time


def missing_sources(cfg: Config) -> list[str]:
    """Sources without a finished clean version. The version is written after validation, so half a build counts as none."""
    state = load_state(cfg)["sources"]
    return [s for s in NEEDED if not state.get(s, {}).get("version")
            or not all((cfg.paths.clean / f).exists() for f in CLEAN_OUTPUTS[s])]


def prepare(cfg: Config) -> list[str]:
    todo = missing_sources(cfg)
    if todo:
        LOG.info("prepare: building %s", ", ".join(todo))
        dataset_provider_pipeline(cfg, todo, visualize=False)
    return todo


def next_run(now, at: str, tz: str) -> pd.Timestamp:
    """The next time the clock of the city shows ``at`` (HH:MM)."""
    local = pd.Timestamp(now).tz_convert(tz)
    today = local.tz_localize(None).normalize()
    for days in (0, 1):
        t = (today + pd.Timedelta(days=days) + pd.Timedelta(f"{at}:00")).tz_localize(
            tz, ambiguous=True, nonexistent="shift_forward")
        if t > local:
            return t
    raise AssertionError("unreachable")


def is_current(cfg: Config, now, max_age_hours: float = 24) -> bool:
    """Every scheduled source was checked in the last hours, and its last update did not fail."""
    state = load_state(cfg)["sources"]
    for s in cfg["schedule"]["sources"]:
        st = state.get(s, {})
        last = parse_iso(st.get("last_check"))
        if last is None or pd.Timestamp(now) - last > pd.Timedelta(hours=max_age_hours):
            return False
        if str(st.get("status")).startswith("update failed"):
            return False
    return True


def run_once(cfg: Config) -> bool:
    """One update. False when a source could not be checked or updated; its current version is kept."""
    try:
        # the update periods are ignored: a check at 05:00:00 would find that of yesterday 05:00:10 "not due"
        result = update(cfg, cfg["schedule"]["sources"], ignore_period=True, visualize=False)
    except Exception as exc:  # noqa: BLE001 - the job must survive a full disk or a second update
        LOG.error("update did not run: %s", exc)
        return False
    for source, r in result.items():
        LOG.info("%s: %s", source, r)
    return not any(str(r).startswith(("FAILED", "version check failed")) for r in result.values())


def run_forever(cfg: Config, now=utcnow, sleep=time.sleep) -> None:
    s, tz = cfg["schedule"], cfg["city"]["timezone"]
    ok = is_current(cfg, now()) or run_once(cfg)      # catch up after a pause, but not at every restart
    while True:
        t = next_run(now(), s["time"], tz) if ok else pd.Timestamp(now()) + pd.Timedelta(minutes=s["retry_minutes"])
        LOG.info("next update: %s%s", t.tz_convert(tz).isoformat(timespec="minutes"), "" if ok else " (retry)")
        while (left := (t - pd.Timestamp(now())).total_seconds()) > 0:
            sleep(min(left, SLEEP_S))
        ok = run_once(cfg)
