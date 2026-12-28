"""Command line for the dataset layer.

    accident-risk build      [--source S ...] [--force]   fetch missing sources, clean, validate, report
    accident-risk fetch      [--source S ...] [--force]   download raw snapshots only
    accident-risk clean      [--source S ...]             re-run cleaning + validation on current raw data
    accident-risk validate   [--source S ...]             run the data checks on dataset/clean
    accident-risk report                                  regenerate figures + reports/data_report.html
    accident-risk update     [--source S ...] [--force] [--check-only] [--ignore-period]
    accident-risk status     [--remote]                   local versions (and upstream versions)
    accident-risk archives                                list archived versions
    accident-risk prune      [--dry-run]                  delete outdated archives
    accident-risk restore    ZIP                          make an archived version current again
    accident-risk features   [--check-only]               Phase 4: alignment + district x hour features
    accident-risk harness run --model M [--target T ...] [--horizon H ...] [--folds]
    accident-risk harness models | report | compare       Phase 5: test harness
    accident-risk harness tune [--target T] [--horizon H] [--trials N]    Phase 6: Optuna search for XGBoost
    accident-risk harness search --model M --setting k=v,k=v ...          Phase 7: settings of a deep model
    accident-risk models verify | fetch [-m NAME]         Phases 6-7: pinned upstream model sources
    accident-risk models benchmark -m NAME                Phase 7: rerun a paper's model on its own data
    accident-risk select rule | train | static | ablate | gates | outage | cost | report       Phase 8: choose, train and store the model
    accident-risk serve [--host H] [--port P]             Phase 9: REST API, documentation under /docs
    accident-risk dashboard [--port P]                    Phase 10: web page on top of the API
    accident-risk prepare                                 Phase 11: download what the API needs and does not have
    accident-risk schedule [--once | --check]             Phase 11: daily update of crashes and weather
    accident-risk api-check                               Phase 9: measurements behind the limits of the API

(``python -m accident_risk ...`` works the same way.)
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from .common import LOG, load_config, setup_logging, utcnow
from .sources import ORDER, SOURCES


def _table(rows: list[dict]) -> str:
    if not rows:
        return "(none)"
    cols = list(rows[0])
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    line = "  ".join(c.ljust(w[c]) for c in cols)
    out = [line, "  ".join("-" * w[c] for c in cols)]
    out += ["  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols) for r in rows]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="accident-risk", description="Dataset layer: acquire, clean, verify, update.")
    p.add_argument("--config", type=Path, help="config.yaml (default: config/config.yaml)")
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_sources(sp):
        sp.add_argument("--source", "-s", action="append", choices=ORDER, help="limit to a source (repeatable)")

    sp = sub.add_parser("build", help="dataset_provider_pipeline: fetch (if missing) + clean + validate + report")
    with_sources(sp)
    sp.add_argument("--force", action="store_true", help="re-download even if a raw snapshot exists")
    sp.add_argument("--no-report", action="store_true")
    sp = sub.add_parser("fetch", help="download raw snapshots only")
    with_sources(sp)
    sp.add_argument("--force", action="store_true")
    sp = sub.add_parser("clean", help="clean + validate the current raw snapshots")
    with_sources(sp)
    sp.add_argument("--no-report", action="store_true")
    sp = sub.add_parser("validate", help="run the data checks on dataset/clean")
    with_sources(sp)
    sub.add_parser("report", help="regenerate the visual report")
    sp = sub.add_parser("update", help="get the latest upstream version of changed sources")
    with_sources(sp)
    sp.add_argument("--force", action="store_true", help="rebuild even if upstream did not change")
    sp.add_argument("--check-only", action="store_true", help="only report whether updates are available")
    sp.add_argument("--ignore-period", action="store_true", help="check now even if the update period has not passed")
    sp.add_argument("--no-report", action="store_true", help="do not draw the figures again")
    sp = sub.add_parser("status", help="local versions of every source")
    sp.add_argument("--remote", action="store_true", help="also query upstream versions")
    sub.add_parser("archives", help="list archived versions")
    sp = sub.add_parser("prune", help="delete archives older than archive.outdated_after_days")
    sp.add_argument("--dry-run", action="store_true")
    sp = sub.add_parser("restore", help="restore an archived version")
    sp.add_argument("zip", type=Path)
    sp = sub.add_parser("features", help="Phase 4: align sources to districts and build the feature table")
    sp.add_argument("--check-only", action="store_true", help="only run the checks on the existing table")
    hp = sub.add_parser("harness", help="Phase 5: run models through the common test harness")
    hsub = hp.add_subparsers(dest="hcmd", required=True)
    sp = hsub.add_parser("run", help="fit + evaluate a registered model")
    sp.add_argument("--model", "-m", action="append", required=True, help="registered adapter (repeatable)")
    sp.add_argument("--target", "-t", action="append", choices=["any", "injury"], help="default: any")
    sp.add_argument("--horizon", "-H", action="append", type=int, help="hours, default: 1")
    sp.add_argument("--folds", action="store_true", help="also run the rolling-origin folds")
    sp.add_argument("--param", "-p", action="append", default=[], help="adapter parameter key=value")
    sp.add_argument("--no-mlflow", action="store_true")
    hsub.add_parser("models", help="list registered models")
    hsub.add_parser("report", help="comparison table and PR curves over all logged runs")

    sp = hsub.add_parser("compare", help="weekly block bootstrap of the test PR-AUC gap to a reference model")
    sp.add_argument("--reference", "-r", default="xgboost")
    sp.add_argument("--reps", type=int, default=200)
    sp = hsub.add_parser("tune", help="Optuna search for XGBoost on the validation year")
    sp.add_argument("--target", "-t", choices=["any", "injury"], default="any")
    sp.add_argument("--horizon", "-H", type=int, default=1)
    sp.add_argument("--trials", type=int, default=20)
    sp = hsub.add_parser("search", help="score settings of a deep model on the validation year")
    sp.add_argument("--model", "-m", required=True, choices=["lstm", "tgcn", "stgcn"])
    sp.add_argument("--setting", "-s", action="append", required=True, help="key=value,key=value (repeatable)")
    sp.add_argument("--target", "-t", choices=["any", "injury"], default="any")
    sp.add_argument("--horizon", "-H", type=int, default=1)

    mp = sub.add_parser("models", help="Phases 6-7: upstream sources of the learned models")
    msub = mp.add_subparsers(dest="mcmd", required=True)
    for c, h in (("verify", "compare every upstream file with its pinned git hash"),
                 ("fetch", "download missing upstream code and benchmark data")):
        sp = msub.add_parser(c, help=h)
        sp.add_argument("--model", "-m", action="append")
    sp = msub.add_parser("benchmark", help="train a paper's model on the paper's own data")
    sp.add_argument("--model", "-m", required=True, choices=["tgcn", "stgcn", "gsnet"])
    sp.add_argument("--epochs", type=int, help="default: the upstream maximum, see models/benchmarks.py")
    sp.add_argument("--steps", type=int, help="time steps ahead (tgcn: 15 min each, stgcn: 5 min, gsnet: 1 h)")

    xp = sub.add_parser("select", help="Phase 8: choose the model, train and store it, ablation, report")
    xsub = xp.add_subparsers(dest="xcmd", required=True)
    xsub.add_parser("rule", help="apply the 0.02 rule to the logged runs")
    sp = xsub.add_parser("train", help="train the selected model per task and store it in trained_models/")
    sp.add_argument("--no-mlflow", action="store_true")
    sp.add_argument("--live", action="store_true", help="the version for live use: only features known in time")
    xsub.add_parser("static", help="store the fixed inputs of the live models (roads, usual traffic and taxi) with them")
    sp = xsub.add_parser("ablate", help="refit without one feature group at a time (continues when interrupted)")
    sp.add_argument("--target", "-t", choices=["any", "injury"])
    sp.add_argument("--horizon", "-H", type=int)
    xsub.add_parser("gates", help="T-GCN with the gate defect of its published code corrected")
    xsub.add_parser("outage", help="score the stored models with a live source missing")
    xsub.add_parser("cost", help="size and time per request of every model")
    xsub.add_parser("report", help="figures and LaTeX tables of the comparison and model documents")

    sp = sub.add_parser("serve", help="Phase 9: start the REST API")
    sp.add_argument("--host", help="default: config.yaml: api.host")
    sp.add_argument("--port", type=int, help="default: config.yaml: api.port")
    sp = sub.add_parser("dashboard", help="Phase 10: start the dashboard (the API must be running)")
    sp.add_argument("--host", help="default: config.yaml: dashboard.host")
    sp.add_argument("--port", type=int, help="default: config.yaml: dashboard.port")
    sub.add_parser("prepare", help="Phase 11: download what the API needs and does not have yet")
    sp = sub.add_parser("schedule", help="Phase 11: update crashes and weather every day, see config.yaml: schedule")
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--once", action="store_true", help="one update now, then stop (for cron)")
    g.add_argument("--check", action="store_true", help="only tell whether the last good check is recent")
    sub.add_parser("api-check", help="Phase 9: effect of old crash data and of the forecast service on the scores")

    a = p.parse_args(argv)
    setup_logging(a.log_level)
    cfg = load_config(a.config)
    if a.cmd == "dashboard":                          # needs neither the data nor their libraries
        return _dashboard(cfg, a)
    if a.cmd != "serve":                              # the API only reads
        cfg.paths.ensure()

    from . import pipeline as pl

    if a.cmd == "build":
        res = pl.dataset_provider_pipeline(cfg, a.source, fetch=True, force=a.force, visualize=not a.no_report)
        print(_table([{"source": k, "clean version": f"v{v}"} for k, v in res.items()]))
    elif a.cmd == "fetch":
        for name in [s for s in ORDER if s in (a.source or ORDER)]:
            m = SOURCES[name](cfg).fetch(cfg.paths.raw_dir(name), force=a.force)
            print(f"{name}: upstream {m['upstream_version']}, {len(m['files'])} files")
    elif a.cmd == "clean":
        res = pl.dataset_provider_pipeline(cfg, a.source, fetch=False, visualize=not a.no_report)
        print(_table([{"source": k, "clean version": f"v{v}"} for k, v in res.items()]))
    elif a.cmd == "validate":
        from .validate import check_manifest, run_checks
        checks = [c for s in ORDER if s in (a.source or ORDER) for c in run_checks(cfg, s)]
        checks += check_manifest(cfg, cfg.paths.clean)
        print(_table([{"source": c.source, "check": c.name, "result": "PASS" if c.ok else "FAIL",
                       "detail": c.detail[:90]} for c in checks]))
        return 0 if all(c.ok for c in checks) else 1
    elif a.cmd == "report":
        from .visualize import make_report
        print(make_report(cfg))
    elif a.cmd == "update":
        res = pl.update(cfg, a.source, force=a.force, check_only=a.check_only, ignore_period=a.ignore_period,
                        visualize=not a.no_report)
        print(_table([{"source": k, "result": v} for k, v in res.items()]))
        return 1 if any(str(v).startswith("FAILED") for v in res.values()) else 0
    elif a.cmd == "status":
        print(_table(pl.status(cfg, remote=a.remote)))
    elif a.cmd == "archives":
        print(_table([{k: (v if k != "path" else v.name) for k, v in e.items() if k != "mtime"}
                      for e in pl.list_archives(cfg)]))
    elif a.cmd == "prune":
        removed = pl.prune_archives(cfg, dry_run=a.dry_run)
        print("\n".join(p.name for p in removed) or "nothing to remove")
    elif a.cmd == "restore":
        print(f"restored {pl.restore_archive(cfg, a.zip)}")
    elif a.cmd == "features":
        from .features import build_features, check_features, load_features
        if not a.check_only:
            meta = build_features(cfg)
            print(f"feature table v{meta['version']}: {meta['rows']:,} rows, "
                  f"{sum(map(len, meta['groups'].values()))} features in {len(meta['groups'])} groups")
        df, meta = load_features(cfg)
        checks = check_features(df, meta)
        print(_table([{"check": c.name, "result": "PASS" if c.ok else "FAIL", "detail": c.detail[:80]}
                      for c in checks]))
        return 0 if all(c.ok for c in checks) else 1
    elif a.cmd == "harness":
        return _harness(cfg, a)
    elif a.cmd == "models":
        return _models(cfg, a)
    elif a.cmd == "select":
        return _select(cfg, a)
    elif a.cmd == "api-check":
        from .api.checks import crash_age, weather_source
        print(crash_age(cfg).round(4).to_string(index=False))
        print(weather_source(cfg).round(4).to_string(index=False))
    elif a.cmd == "prepare":
        from .schedule import prepare
        print("built: " + ", ".join(prepare(cfg) or ["nothing, all data are here"]))
    elif a.cmd == "schedule":
        from . import schedule
        if a.check:
            return 0 if schedule.is_current(cfg, utcnow(), 2 * 24) else 1
        if a.once:
            return 0 if schedule.run_once(cfg) else 1
        schedule.run_forever(cfg)
    elif a.cmd == "serve":
        import uvicorn

        from .api.app import create_app
        from .api.service import RiskService
        service = RiskService(cfg)
        threading.Thread(target=service.weather.status, daemon=True).start()       # so the first visitor need not wait
        uvicorn.run(create_app(service), host=a.host or cfg["api"]["host"], port=a.port or cfg["api"]["port"])
    return 0


def _params(pairs: list[str]) -> dict:
    out = {}
    for kv in pairs:
        k, v = kv.split("=", 1)
        try:
            out[k] = float(v) if "." in v or "e" in v.lower() else int(v)
        except ValueError:
            out[k] = v
    return out


def _harness(cfg, a) -> int:
    from .harness.adapters import REGISTRY
    if a.hcmd == "models":
        from .models import load_adapters
        load_adapters()
        print(_table([{"model": k, "description": v.description} for k, v in sorted(REGISTRY.items())]))
    elif a.hcmd == "run":
        from .harness.runner import load_harness_frame, run_experiment
        targets, horizons = a.target or ["any"], a.horizon or [1]
        params = _params(a.param)
        df, meta = load_harness_frame(cfg, [f"y_{t}_h{h}" for t in targets for h in horizons])
        rows = []
        for m in a.model:
            for t in targets:
                for h in horizons:
                    s = run_experiment(cfg, m, t, h, params, folds=a.folds, df=df, meta=meta,
                                       use_mlflow=False if a.no_mlflow else None)
                    te = s["test"]
                    rows.append({"run": s["run_id"], "test PR-AUC": f"{te['pr_auc']:.4f}",
                                 "base rate": f"{te['base_rate']:.4f}", "ROC-AUC": f"{te['roc_auc']:.4f}",
                                 "F1": f"{te['f1']:.4f}", "Brier": f"{te['brier']:.4f}"})
        print(_table(rows))
    elif a.hcmd == "report":
        from .harness.report import make_report
        print(make_report(cfg))
    elif a.hcmd == "compare":
        from .harness.report import make_report
        from .harness.significance import compare
        t = compare(cfg, a.reference, a.reps)
        print(t.round(4).to_string(index=False) if len(t) else "no runs with stored predictions")
        print(make_report(cfg))
    elif a.hcmd == "tune":
        from .models.xgboost.tune import tune
        print(tune(cfg, a.target, a.horizon, a.trials))
    elif a.hcmd == "search":
        from .models.search import search
        t = search(cfg, a.model, [_params(s.split(",")) for s in a.setting], a.target, a.horizon)
        print(t[["setting", "val_pr_auc", "best_epoch", "epochs_run", "fit_seconds"]].to_string(index=False))
    return 0


def _select(cfg, a) -> int:
    from . import selection as sel
    if a.xcmd == "report":
        from .selection_report import make_report
        print("\n".join(str(f) for f in make_report(cfg)))
        return 0
    if a.xcmd == "static":
        from .features import store_live_static
        print("\n".join(str(f) for f in store_live_static(cfg)))
        return 0
    if a.xcmd == "ablate":
        only = [(t, h) for t, h in sel.tasks(cfg) if a.target in (None, t) and a.horizon in (None, h)]
        t = sel.ablate(cfg, only)
    elif a.xcmd == "train":
        t = sel.train(cfg, use_mlflow=not a.no_mlflow, live=a.live)
    else:
        t = {"rule": sel.apply_rule, "gates": sel.tgcn_gates, "outage": sel.outage, "cost": sel.cost}[a.xcmd](cfg)
    print(t.drop(columns=[c for c in t if c.endswith("_run") or c.endswith("sha256")]).round(4).to_string(index=False))
    return 0


def _dashboard(cfg, a) -> int:
    import os
    import subprocess
    d = cfg["dashboard"]
    os.environ.setdefault("ACCIDENT_RISK_API", d["api_url"])
    return subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(Path(__file__).parent / "dashboard" / "app.py"),
        "--server.address", a.host or d["host"], "--server.port", str(a.port or d["port"]), "--server.headless", "true",
        "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal", "--theme.base", "light",
        "--theme.primaryColor", "#257de0"])


def _models(cfg, a) -> int:
    from .models import fetch
    root = Path(cfg["_base"])
    if a.mcmd == "benchmark":
        from .models.benchmarks import run_benchmark
        print(run_benchmark(cfg, a.model, a.epochs, a.steps))
        return 0
    names = a.model or [d.name for d in fetch.model_dirs()]
    if a.mcmd == "fetch":
        for m in names:
            for f in fetch.fetch(m, root):
                print("fetched", f)
    rows = [r for m in names for r in fetch.check(m, root)]
    summary = {}
    for r in rows:
        k = (r["model"], r["kind"], "yes" if r["committed"] else "no (fetched)")
        summary.setdefault(k, {"ok": 0, "missing": 0, "modified": 0})[r["state"]] += 1
    print(_table([{"model": m, "kind": k, "in git": c, **v} for (m, k, c), v in summary.items()]))
    bad = [r for r in rows if r["state"] == "modified" or (r["state"] == "missing" and r["committed"])]
    for r in bad:
        print(f"{r['state']}: {r['model']}/{r['file']}")
    return 1 if bad else 0


if __name__ == "__main__":
    LOG.debug("cli")
    sys.exit(main())
