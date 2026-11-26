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
    accident-risk harness models | report                 Phase 5: test harness

(``python -m accident_risk ...`` works the same way.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .common import LOG, load_config, setup_logging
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

    a = p.parse_args(argv)
    setup_logging(a.log_level)
    cfg = load_config(a.config)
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
        res = pl.update(cfg, a.source, force=a.force, check_only=a.check_only, ignore_period=a.ignore_period)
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
    return 0


def _harness(cfg, a) -> int:
    from .harness.adapters import REGISTRY
    if a.hcmd == "models":
        print(_table([{"model": k, "description": v.description} for k, v in sorted(REGISTRY.items())]))
    elif a.hcmd == "run":
        from .harness.runner import load_harness_frame, run_experiment
        targets, horizons = a.target or ["any"], a.horizon or [1]
        params = {}
        for kv in a.param:
            k, v = kv.split("=", 1)
            try:
                params[k] = float(v) if "." in v or "e" in v.lower() else int(v)
            except ValueError:
                params[k] = v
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
    return 0


if __name__ == "__main__":
    LOG.debug("cli")
    sys.exit(main())
