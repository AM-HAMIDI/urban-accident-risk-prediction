"""Comparison report over all logged harness runs (latest run per model / target / horizon).

Writes to ``reports/harness/``:
  comparison.csv / comparison.md     one row per model x target x horizon
  pr_curves_<target>_h<h>.png        test PR curves of all models on one plot
  risk_levels_<target>_h<h>.png      observed test crash rate per frozen risk level, per model
  district_pr_auc_<target>_h<h>.png  per-district test PR-AUC of every model (error map input)
  reliability_<target>_h<h>.png      predicted probability against observed crash rate
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..common import Config, iso, utcnow  # noqa: E402
from .evaluate import LEVELS  # noqa: E402

# one fixed style per model, so a model looks the same in every figure: learned models have a hue, the
# models that only count rates are grey and told apart by the line pattern
STYLES = {"xgboost": ("#257de0", "-"), "lstm": ("#f47230", "-"), "tgcn": ("#00b894", "-"),
          "stgcn": ("#f2a600", "-"), "logistic_regression": ("#ee7fac", "-"),
          "historical_rate": ("#4d4d4d", "--"), "district_rate": ("#808080", "-."), "prior": ("#b3b3b3", ":")}
SPARE = [("#008a17", "-"), ("#6a4ce2", "-"), ("#ec4647", "-")]           # models added later

OUTSIDE = {"frameon": False, "fontsize": 9, "loc": "center left", "bbox_to_anchor": (1.0, 0.5)}


def style(model: str, models: list[str]) -> dict:
    new = sorted(m for m in set(models) if m not in STYLES)
    color, line = STYLES[model] if model in STYLES else SPARE[new.index(model) % len(SPARE)]
    return {"color": color, "linestyle": line}


def latest_runs(cfg: Config) -> list[dict]:
    runs = {}
    for f in sorted((cfg.paths.harness / "runs").glob("*/summary.json")):
        s = json.loads(f.read_text())
        s["_dir"] = f.parent
        runs[s["name"]] = s  # sorted by run id (timestamp) -> the latest wins
    return list(runs.values())


def comparison_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for s in runs:
        p, te, va = s["params"], s["test"], s["val"]
        crit = next((r for r in s.get("levels_test", []) if r["level"] == "Critical"), {})
        folds = pd.DataFrame(s.get("folds") or [])
        rows.append({
            "model": p["model"], "target": p["target"], "horizon_h": p["horizon_h"],
            "test_base_rate": te["base_rate"], "test_pr_auc": te["pr_auc"], "test_pr_auc_lift": te["pr_auc_lift"],
            "test_roc_auc": te["roc_auc"], "test_brier": te["brier"], "test_precision": te.get("precision"),
            "test_recall": te.get("recall"), "test_f1": te.get("f1"), "val_pr_auc": va["pr_auc"],
            "folds_pr_auc_mean": folds["pr_auc"].mean() if len(folds) else None,
            "folds_pr_auc_std": folds["pr_auc"].std(ddof=0) if len(folds) else None,
            "critical_crash_rate": crit.get("crash_rate"), "critical_lift": crit.get("lift"),
            "critical_share_of_crashes": crit.get("share_of_crashes"),
            "fit_seconds": s["cost"]["fit_seconds"], "run_id": s["run_id"],
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["target", "horizon_h", "test_pr_auc"], ascending=[True, True, False])


def _fmt(v, digits=4):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def _significance_lines(cfg: Config, runs: list[dict]) -> list[str]:
    """The table of ``harness compare``, without rows that belong to runs that were replaced since."""
    f = cfg.paths.harness / "significance.csv"
    if not f.exists():
        return []
    t = pd.read_csv(f)
    current = {s["run_id"] for s in runs}
    t = t[t["run_id"].isin(current) & t["reference_run_id"].isin(current)]
    if t.empty:
        return []
    out = ["## Is the difference real?", "",
           f"Test PR-AUC minus that of `{t['reference'].iloc[0]}`, with a 95 % interval from a paired bootstrap over "
           f"whole weeks ({t['reps'].iloc[0]} draws). If the interval contains 0, one test year cannot tell the two "
           "models apart.", "", "| target | horizon | model | difference | 95 % interval |", "|---|---:|---|---:|---:|"]
    for _, r in t.sort_values(["target", "horizon_h", "difference"], ascending=[True, True, False]).iterrows():
        out.append(f"| {r.target} | {r.horizon_h} h | {r.model} | {r.difference:+.4f} | {r.ci_low:+.4f} … {r.ci_high:+.4f} |")
    return [*out, ""]


def _shap_lines(runs: list[dict], top: int = 10) -> list[str]:
    out = []
    for s in sorted(runs, key=lambda s: (s["params"]["target"], s["params"]["horizon_h"])):
        f = s["_dir"] / "shap_importance.csv"
        if f.exists():
            t = pd.read_csv(f).head(top)
            names = ", ".join(f"`{r.feature}` {r.mean_abs_shap:.3f}" for r in t.itertuples())
            out.append(f"* **{s['params']['target']}, {s['params']['horizon_h']} h** ({s['params']['model']}): {names}")
    return ["## Most important features", "", f"Mean absolute SHAP value (log-odds) on validation rows, top {top}.", "",
            *out, ""] if out else []


def _markdown(t: pd.DataFrame, figures: list[str], extra: list[str] | None = None) -> str:
    out = ["# Test harness: model comparison", "",
           f"Generated {iso(utcnow())}. Latest run per model / target / horizon. Threshold (max F1) and risk-level "
           "cuts are chosen on validation (2024) and applied unchanged to test (2025). "
           "PR-AUC lift = PR-AUC / base rate (1.0 = no skill).", ""]
    for (target, h), g in t.groupby(["target", "horizon_h"], sort=True):
        out += [f"## Target `{target}`, horizon {h} h  (test base rate {g['test_base_rate'].iloc[0]:.4f})", "",
                "| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate "
                "| Critical lift | crashes in Critical | fit s |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in g.iterrows():
            folds = (f"{r.folds_pr_auc_mean:.4f} ± {r.folds_pr_auc_std:.4f}"
                     if r.folds_pr_auc_mean is not None and not pd.isna(r.folds_pr_auc_mean) else "–")
            out.append(f"| {r.model} | **{_fmt(r.test_pr_auc)}** | {_fmt(r.test_pr_auc_lift, 2)} | "
                       f"{_fmt(r.test_roc_auc)} | {_fmt(r.test_brier)} | {_fmt(r.test_precision, 3)} | "
                       f"{_fmt(r.test_recall, 3)} | {_fmt(r.test_f1, 3)} | {folds} | {_fmt(r.critical_crash_rate, 3)} "
                       f"| {_fmt(r.critical_lift, 2)} | {_fmt(r.critical_share_of_crashes, 3)} | "
                       f"{_fmt(r.fit_seconds, 2)} |")
        out.append("")
    out += extra or []
    if figures:
        out += ["## Figures", ""] + [f"![{Path(f).stem}](figures/{Path(f).name})" for f in figures] + [""]
    return "\n".join(out)


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#1a1a1a")
    ax.set_xlabel(xlabel, color="#555")
    ax.set_ylabel(ylabel, color="#555")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _figures(runs: list[dict], out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    files = []
    groups: dict[tuple, list[dict]] = {}
    for s in runs:
        groups.setdefault((s["params"]["target"], s["params"]["horizon_h"]), []).append(s)
    names = [s["params"]["model"] for s in runs]
    for (target, h), ss in sorted(groups.items()):
        ss = sorted(ss, key=lambda s: -s["test"]["pr_auc"])
        looks = [style(s["params"]["model"], names) for s in ss]
        base = ss[0]["test"]["base_rate"]
        # PR curves
        fig, ax = plt.subplots(figsize=(9.5, 5))
        for i, s in enumerate(ss):
            pr = json.loads((s["_dir"] / "pr_curve_test.json").read_text())
            ax.step([0.0, *pr["recall"]], [pr["precision"][0], *pr["precision"]], where="pre", **looks[i], linewidth=2,
                    label=f"{s['params']['model']} (PR-AUC {s['test']['pr_auc']:.3f})")
        ax.axhline(base, color="#999", linestyle="--", linewidth=1, label=f"base rate {base:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        _style(ax, f"Test PR curves: {target} crash, next {h} h", "recall", "precision")
        ax.legend(**OUTSIDE)
        f = out / f"pr_curves_{target}_h{h}.png"
        fig.tight_layout()
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(str(f))
        # risk levels
        fig, ax = plt.subplots(figsize=(9.5, 4))
        width = 0.8 / len(ss)
        for i, s in enumerate(ss):
            lv = pd.DataFrame(s["levels_test"]).set_index("level").reindex(LEVELS)
            xs = [j + (i - (len(ss) - 1) / 2) * width for j in range(len(LEVELS))]
            ax.bar(xs, lv["crash_rate"], width=width * 0.9, color=looks[i]["color"],
                   label=s["params"]["model"])
        ax.axhline(base, color="#999", linestyle="--", linewidth=1, label="base rate")
        ax.set_xticks(range(len(LEVELS)), LEVELS)
        _style(ax, f"Observed test crash rate per frozen risk level: {target}, {h} h", "", "crash rate")
        ax.legend(**OUTSIDE)
        f = out / f"risk_levels_{target}_h{h}.png"
        fig.tight_layout()
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(str(f))
        # per-district PR-AUC
        fig, ax = plt.subplots(figsize=(11, 4))
        lines: dict[tuple, tuple[pd.DataFrame, list[str]]] = {}  # identical curves share one line
        for s in ss:
            b = pd.read_csv(s["_dir"] / "breakdown_test.csv")
            b = b[b["dimension"] == "district"].astype({"group": int}).sort_values("group")
            lines.setdefault(tuple(b["pr_auc"].round(6)), (b, []))[1].append(s["params"]["model"])
        for b, same in lines.values():
            label = " = ".join(same) + (" (constant per district = district base rate)" if len(same) > 1 else "")
            ax.plot(b["group"].astype(str), b["pr_auc"], marker="o", markersize=4, **style(same[0], names),
                    linewidth=1.5, label=label)
        _style(ax, f"Test PR-AUC per police district: {target}, {h} h", "district", "PR-AUC")
        ax.legend(**OUTSIDE)
        f = out / f"district_pr_auc_{target}_h{h}.png"
        fig.tight_layout()
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(str(f))
        # reliability (runs made before the calibration table existed have no curve)
        tables = [(s, look, s["_dir"] / "calibration_test.csv") for s, look in zip(ss, looks)]
        tables = [(s, look, pd.read_csv(c)) for s, look, c in tables if c.exists()]
        if tables:
            fig, ax = plt.subplots(figsize=(9, 5.5))
            top = max(c[["mean_predicted", "observed_rate"]].to_numpy().max() for _, _, c in tables) * 1.05
            ax.plot([0, top], [0, top], color="#999", linewidth=1, label="perfectly calibrated")
            for s, look, c in tables:
                ax.plot(c["mean_predicted"], c["observed_rate"], marker="o", markersize=5, **look, linewidth=1.5,
                        label=f"{s['params']['model']} (Brier {s['test']['brier']:.3f})")
            _style(ax, f"Reliability on test: {target} crash, next {h} h", "mean predicted probability",
                   "observed crash rate")
            ax.legend(**OUTSIDE)
            f = out / f"reliability_{target}_h{h}.png"
            fig.tight_layout()
            fig.savefig(f, dpi=130)
            plt.close(fig)
            files.append(str(f))
    return files


def make_report(cfg: Config) -> Path:
    runs = latest_runs(cfg)
    out = cfg.paths.harness
    out.mkdir(parents=True, exist_ok=True)
    t = comparison_table(runs)
    t.to_csv(out / "comparison.csv", index=False)
    figs = _figures(runs, out / "figures") if runs else []
    md = out / "comparison.md"
    md.write_text(_markdown(t, figs, _significance_lines(cfg, runs) + _shap_lines(runs)) if len(t) else "# Test harness: model comparison\n\nNo runs yet.\n")
    return md
