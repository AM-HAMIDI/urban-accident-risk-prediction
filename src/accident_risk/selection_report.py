"""Figures and LaTeX tables of the two P8 documents.

``doc/model_comparison.pdf`` (results) and ``doc/models_explained.pdf`` (how the models work) read their figures from
``reports/selection/figures/`` and their tables from ``doc/tex/generated/``. Both are written here from the logged
runs, the stored models and the tables of :mod:`accident_risk.selection`, so no number is copied by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from .common import Config, read_json  # noqa: E402
from .harness.evaluate import LEVELS  # noqa: E402
from .harness.report import STYLES, latest_runs  # noqa: E402
from .harness.runner import load_graph  # noqa: E402
from .harness.store import load_model  # noqa: E402
from .selection import task_name, tasks  # noqa: E402

NAMES = {"xgboost": "XGBoost", "stgcn": "STGCN", "tgcn": "T-GCN", "lstm": "LSTM",
         "logistic_regression": "Logistic regression", "historical_rate": "Historical rate",
         "district_rate": "District rate", "prior": "Prior"}
LEARNED = ["xgboost", "stgcn", "tgcn", "lstm", "logistic_regression"]
DEEP = ["stgcn", "tgcn", "lstm"]
GROUPS = {"calendar": "Calendar", "history": "Crash history", "neighbours": "Neighbour crashes", "road": "Roads",
          "traffic": "Traffic", "taxi": "Taxi", "weather": "Weather"}
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
LEVEL_COLORS = {"Low": "#0aac23", "Medium": "#fbb315", "High": "#f18a59", "Critical": "#dc3c3d"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
WIDTH = 7.2                                                                 # text width of the documents, inches

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb",
                     "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42, "axes.linewidth": 0.8})


def title(target: str, h: int) -> str:
    return f"{'Any crash' if target == 'any' else 'Injury crash'}, next {h} h"


def _ax(ax, name: str = "", x: str = "", y: str = "", grid: str = "both"):
    ax.set_title(name, loc="left", fontweight="bold", color=INK)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


class Report:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.sel = cfg.paths.selection
        self.figs = self.sel / "figures"
        self.tex = Path(cfg["_base"]) / "doc" / "tex" / "generated"
        self.figs.mkdir(parents=True, exist_ok=True)
        self.tex.mkdir(parents=True, exist_ok=True)
        self.runs = {r["name"]: r for r in latest_runs(cfg)}
        self.tasks = tasks(cfg)
        self.files: list[Path] = []

    # ------------------------------------------------------------------ helpers
    def run(self, model, target, h):
        return self.runs[f"{model}_{task_name(target, h)}"]

    def table(self, model, target, h, name):
        return pd.read_csv(self.run(model, target, h)["_dir"] / f"{name}.csv")

    def save(self, fig, name):
        f = self.figs / f"{name}.pdf"
        fig.savefig(f, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
        plt.close(fig)
        self.files.append(f)

    def grid(self, height, **kw):
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, height), constrained_layout=True, **kw)
        return fig, list(zip(axes.ravel(), self.tasks))

    def latex(self, name: str, head: list[str], rows: list[list[str]], align: str, rules: tuple = ()):
        """A booktabs tabular; ``rules`` are the row numbers that get a thin line above them."""
        out = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(rf"\textbf{{{h}}}" for h in head) + r" \\",
               r"\midrule"]
        for i, r in enumerate(rows):
            if i in rules:
                out.append(r"\midrule")
            out.append(" & ".join(r) + r" \\")
        f = self.tex / f"{name}.tex"
        f.write_text("\n".join(["% written by `accident-risk select report`", *out, r"\bottomrule", r"\end{tabular}", ""]))
        self.files.append(f)

    # ------------------------------------------------------------------ comparison: figures
    def fig_pr_auc(self):
        fig, panels = self.grid(4.9)
        models = list(NAMES)
        for ax, (t, h) in panels:
            v = [self.run(m, t, h)["test"]["pr_auc"] for m in models]
            base = self.run("prior", t, h)["test"]["base_rate"]
            pos = np.arange(len(models))[::-1]
            ax.barh(pos, v, height=0.62, color=[STYLES[m][0] for m in models])
            for p, x in zip(pos, v):
                ax.text(x + max(v) * 0.015, p, f"{x:.3f}", va="center", color=INK, fontsize=7.5)
            ax.axvline(base, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
            ax.set_yticks(pos, [NAMES[m] for m in models])
            ax.set_xlim(0, max(v) * 1.16)
            _ax(ax, title(t, h), f"test PR-AUC (dashed: no skill, {base:.3f})", grid="x")
            ax.tick_params(axis="y", length=0, labelcolor=INK)
        self.save(fig, "pr_auc")

    def fig_gain(self):
        s = pd.read_csv(self.cfg.paths.harness / "significance.csv").set_index(["target", "horizon_h", "model"])
        fig, panels = self.grid(3.7, sharex=True)
        models = [*DEEP, "logistic_regression", "historical_rate"]
        need = self.cfg["selection"]["min_gain"]
        for ax, (t, h) in panels:
            for i, m in enumerate(models[::-1]):
                r = s.loc[(t, h, m)]
                ax.plot([r.ci_low, r.ci_high], [i, i], color=STYLES[m][0], linewidth=2, marker="|", markersize=7)
                ax.plot(r.difference, i, "o", color=STYLES[m][0], markersize=5)
            ax.axvline(0, color=BLUE, linewidth=1.4)
            ax.axvline(need, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
            ax.set_yticks(range(len(models)), [NAMES[m] for m in models[::-1]])
            ax.set_xlim(-0.024, 0.024)
            ax.set_ylim(-0.6, len(models) - 0.4)
            _ax(ax, title(t, h), grid="x")
            ax.tick_params(axis="y", length=0, labelcolor=INK)
        for ax, _ in panels[2:]:
            ax.set_xlabel("test PR-AUC minus XGBoost (dashed: needed to win)")
        self.save(fig, "gain")

    def fig_pr_curves(self):
        fig, panels = self.grid(5.6)
        for ax, (t, h) in panels:
            for m in ["historical_rate", *LEARNED[::-1]]:
                pr = json.loads((self.run(m, t, h)["_dir"] / "pr_curve_test.json").read_text())
                r, q = np.array(pr["recall"]), np.array(pr["precision"])
                r, q = r[r > 0.004], q[r > 0.004]                    # a handful of rows: precision jumps between 0 and 1
                ax.step(r, q, where="pre", color=STYLES[m][0], linestyle=STYLES[m][1], linewidth=1.5, label=NAMES[m])
            base = self.run("prior", t, h)["test"]["base_rate"]
            ax.axhline(base, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), label="No skill")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, min(1.02, 2.2 * max(self.run("xgboost", t, h)["test"]["pr_auc"], base)))
            _ax(ax, title(t, h), "recall", "precision")
        hd, lb = panels[0][0].get_legend_handles_labels()
        fig.legend(hd[::-1], lb[::-1], loc="outside lower center", ncol=4)
        self.save(fig, "pr_curves")

    def fig_years(self):
        fig, panels = self.grid(3.9, sharex=True)
        for ax, (t, h) in panels:
            def series(m):
                r = self.run(m, t, h)
                return np.array([*(f["pr_auc"] for f in r["folds"]), r["test"]["pr_auc"]])
            ref = series("xgboost")
            for m in DEEP:
                ax.plot(range(4), series(m) - ref, "-o", color=STYLES[m][0], linewidth=1.8, markersize=5.5,
                        markeredgecolor="white", label=NAMES[m])
            ax.axhline(0, color=BLUE, linewidth=1.4, label="XGBoost")
            ax.set_xticks(range(4), ["2022\nfold 1", "2023\nfold 2", "2024\nfold 3", "2025\ntest"])
            ax.set_ylim(-0.0062, 0.0036)
            _ax(ax, title(t, h), "", "PR-AUC minus XGBoost", grid="y")
        hd, lb = panels[0][0].get_legend_handles_labels()
        fig.legend(hd, lb, loc="outside lower center", ncol=4)
        self.save(fig, "years")

    def _groups(self, model, dim, metric="pr_auc", t="any", h=1):
        b = self.table(model, t, h, "breakdown_test")
        b = b[b["dimension"] == dim]
        idx = b["group"].astype(int) if dim in ("district", "hour") else b["group"]
        return pd.Series(b[metric].to_numpy(), index=idx).sort_index()

    def fig_hours(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), constrained_layout=True)
        for m in ["xgboost", "historical_rate"]:
            s = self._groups(m, "hour")
            a.plot(s.index, s, color=STYLES[m][0], linestyle=STYLES[m][1], linewidth=1.8, label=NAMES[m])
        s = self._groups("xgboost", "hour", "base_rate")
        a.plot(s.index, s, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), label="No skill (crash rate)")
        a.set_ylim(0, 0.95)
        a.legend(loc="upper left")
        _ax(a, "Any crash, 1 h: score per hour of day", "local hour", "PR-AUC")
        ref = self._groups("xgboost", "hour")
        for m in DEEP:
            s = self._groups(m, "hour") - ref
            b.plot(s.index, s, "-o", color=STYLES[m][0], linewidth=1.5, markersize=3.5, label=NAMES[m])
        b.axhline(0, color=BLUE, linewidth=1.4)
        b.legend(loc="lower center", ncol=3)
        b.set_ylim(-0.022, 0.022)
        _ax(b, "Difference from XGBoost", "local hour", "PR-AUC minus XGBoost")
        for ax in (a, b):
            ax.set_xticks(range(0, 24, 4))
        self.save(fig, "hours")

    # ------------------------------------------------------------------ maps
    def _districts(self):
        import geopandas as gpd
        import shapely
        d = pd.read_parquet(self.cfg.paths.clean / "districts.parquet")
        geo = [shapely.from_wkb(g) if isinstance(g, bytes) else g for g in d["geometry"]]
        g = gpd.GeoDataFrame(d.drop(columns="geometry"), geometry=geo, crs=4326)
        return g.to_crs(self.cfg["city"]["projected_crs"]).set_index("district")

    def _map(self, ax, g, colors, light_text=()):
        g.plot(ax=ax, color=[colors[d] for d in g.index], edgecolor="white", linewidth=1)
        for d, p in g.geometry.representative_point().items():
            ax.text(p.x, p.y, str(d), ha="center", va="center", fontsize=6.5, color="white" if d in light_text else INK)
        ax.set_axis_off()
        ax.set_aspect("equal")

    def fig_map_scores(self):
        g = self._districts()
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.1), constrained_layout=True)
        x = self._groups("xgboost", "district")
        gap = self._groups("stgcn", "district") - x
        lim = max(0.01, float(gap.abs().max()))
        for ax, s, cmap, norm, name in (
                (axes[0], x, SEQ, plt.Normalize(x.min(), x.max()), "XGBoost: test PR-AUC per district"),
                (axes[1], gap, DIV, TwoSlopeNorm(0, -lim, lim), "STGCN minus XGBoost")):
            dark = [d for d in s.index if np.dot(cmap(norm(s[d]))[:3], [0.3, 0.59, 0.11]) < 0.5]
            self._map(ax, g, {d: cmap(norm(s[d])) for d in s.index}, dark)
            ax.set_title(name, loc="left", fontweight="bold")
            cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, shrink=0.55, pad=0.01)
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=0)
        self.save(fig, "map_scores")

    def fig_risk_map(self):
        """The stored any-crash 1 h model at three hours of one ordinary week of the test year."""
        p = pd.read_parquet(self.sel / "any_h1" / "predictions_test.parquet")
        cuts = list(self._card("any", 1)["risk_cuts"].values())
        tz = self.cfg["city"]["timezone"]
        g = self._districts()
        hours = [("2025-10-14 04:00", "Tuesday 04:00"), ("2025-10-14 08:00", "Tuesday 08:00"),
                 ("2025-10-17 16:00", "Friday 16:00")]
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.7), constrained_layout=True)
        for ax, (when, name) in zip(axes, hours):
            s = p[p["hour_utc"] == pd.Timestamp(when, tz=tz).tz_convert("UTC")].set_index("district")
            lv = pd.Series(np.array(LEVELS)[np.searchsorted(cuts, s["p"])], index=s.index)
            self._map(ax, g, {d: LEVEL_COLORS[v] for d, v in lv.items()}, lv.index[lv == "Critical"])
            for d in s.index[s["y"] == 1]:
                q = g.geometry[d].representative_point()
                ax.plot(q.x, q.y, "o", markersize=13, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.1)
            ax.set_title(f"{name}, {when[8:10]} Oct 2025", loc="left", fontweight="bold", fontsize=8.5)
        hd = [plt.Rectangle((0, 0), 1, 1, color=LEVEL_COLORS[v]) for v in LEVELS]
        hd.append(plt.Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="none", color=INK))
        fig.legend(hd, [*LEVELS, "a crash happened in this hour"], loc="outside lower center", ncol=5)
        self.save(fig, "risk_map")

    # ------------------------------------------------------------------ calibration, levels, stability
    def fig_reliability(self):
        fig, panels = self.grid(5.6)
        for ax, (t, h) in panels:
            tabs = {m: self.table(m, t, h, "calibration_test") for m in LEARNED}
            top = max(c[["mean_predicted", "observed_rate"]].to_numpy().max() for c in tabs.values()) * 1.05
            ax.plot([0, top], [0, top], color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), label="Perfect")
            for m in LEARNED[::-1]:
                ax.plot(tabs[m]["mean_predicted"], tabs[m]["observed_rate"], "-o", color=STYLES[m][0], linewidth=1.4,
                        markersize=4, label=NAMES[m])
            _ax(ax, title(t, h), "mean predicted probability", "observed rate")
        hd, lb = panels[0][0].get_legend_handles_labels()
        fig.legend(hd[::-1], lb[::-1], loc="outside lower center", ncol=6)
        self.save(fig, "reliability")

    def fig_levels(self):
        fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.3), constrained_layout=True)
        for ax, (t, h) in zip(axes, self.tasks):
            lv = pd.read_csv(self.sel / task_name(t, h) / "levels_test.csv").set_index("level").loc[LEVELS]
            base = self._card(t, h)["scores"]["test"]["base_rate"]
            ax.bar(range(4), lv["crash_rate"], width=0.62, color=[LEVEL_COLORS[v] for v in LEVELS])
            for i, v in enumerate(lv["crash_rate"]):
                ax.text(i, v, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
            ax.axhline(base, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
            ax.set_xticks(range(4), ["Low", "Med.", "High", "Crit."])
            ax.set_ylim(0, lv["crash_rate"].max() * 1.15)
            ax.set_yticks([])
            _ax(ax, title(t, h), grid="")
            ax.set_title(title(t, h), loc="left", fontweight="bold", fontsize=8.3)
            ax.spines["left"].set_visible(False)
        self.save(fig, "levels")

    def fig_months(self):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), constrained_layout=True)
        for ax, (t, h) in zip(axes, (("any", 1), ("injury", 1))):
            m = pd.read_csv(self.sel / task_name(t, h) / "months_test.csv")
            ax.plot(m["group"], m["pr_auc"], "-o", color=BLUE, linewidth=1.8, markersize=5, label="XGBoost PR-AUC")
            ax.plot(m["group"], m["base_rate"], color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), label="No skill")
            ax.set_ylim(0, m["pr_auc"].max() * 1.3)
            ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
            ax.legend(loc="upper left", ncol=2)
            _ax(ax, title(t, h), "month of 2025", "PR-AUC", grid="y")
        self.save(fig, "months")

    def fig_learning(self):
        fig, panels = self.grid(4.6)
        for ax, (t, h) in panels:
            for m in DEEP:
                log = self.table(m, t, h, "training_log")
                best = log["stop_pr_auc"].idxmax()
                ax.plot(log["epoch"], log["stop_pr_auc"], color=STYLES[m][0], linewidth=1.6, label=NAMES[m])
                ax.plot(log["epoch"][best], log["stop_pr_auc"][best], "o", color=STYLES[m][0], markersize=7,
                        markeredgecolor="white")
            ref = self.run("xgboost", t, h)["val"]["pr_auc"]
            ax.axhline(ref, color=BLUE, linewidth=1.4, label="XGBoost, final")
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, max(hi, ref + 0.06 * (ref - lo)))
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            _ax(ax, title(t, h), "epoch", "validation PR-AUC")
        hd, lb = panels[0][0].get_legend_handles_labels()
        fig.legend(hd, lb, loc="outside lower center", ncol=4)
        self.save(fig, "learning")

    # ------------------------------------------------------------------ ablation, outage, cost, importance
    def _change_panels(self, t, key, labels, name, xlabel):
        fig, panels = self.grid(0.9 + 0.33 * 2 * len(labels), sharex=True, sharey=True)
        for ax, (target, h) in panels:
            s = t[(t["target"] == target) & (t["horizon_h"] == h)].set_index(key)
            for i, k in enumerate(list(labels)[::-1]):
                r = s.loc[k]
                ax.barh(i, r.test_change, height=0.55, color=BLUE)
                ax.plot([r.ci_low, r.ci_high], [i, i], color=INK, linewidth=1.1)
                left = min(r.test_change, r.ci_low, 0)
                ax.text(left - 0.0006, i, f"{r.test_change:+.4f}", ha="right", va="center", fontsize=7.5)
            ax.set_yticks(range(len(labels)), list(labels.values())[::-1])
            ax.axvline(0, color=MUTED, linewidth=1)
            _ax(ax, title(target, h), grid="x")
            ax.tick_params(axis="y", length=0, labelcolor=INK)
        lo, hi = t[["test_change", "ci_low"]].min().min(), max(t["ci_high"].max(), 0)
        panels[0][0].set_xlim(lo - 0.24 * (hi - lo), hi + 0.04 * (hi - lo))
        panels[0][0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        for ax, _ in panels[2:]:
            ax.set_xlabel(xlabel)
        self.save(fig, name)

    def fig_ablation(self):
        self._change_panels(pd.read_csv(self.sel / "ablation.csv"), "dropped", GROUPS, "ablation",
                            "change in test PR-AUC without the group")

    def _outage(self):
        t = pd.read_csv(self.sel / "outage.csv")
        t["row"] = [s if m == "stored" else f"{s}|{m}" for s, m in zip(t["scenario"], t["model"])]
        names = {r: r[0].upper() + r[1:] for r in t["row"].unique()}
        late = next(r for r in names if "|" in r)
        names[late] = "All three late, live model"
        order = [r for r in names if r != late]
        order.insert(order.index(late.split("|")[0]) + 1, late)
        return t, {r: names[r] for r in order}

    def fig_outage(self):
        t, names = self._outage()
        self._change_panels(t, "row", {k: v for k, v in names.items() if k != "everything on time"}, "outage",
                            "change in test PR-AUC")

    def fig_outage_level(self):
        t, names = self._outage()
        t = t[(t["target"] == "any") & (t["horizon_h"] == 1)].set_index("row").loc[list(names)[::-1]]
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), constrained_layout=True, sharey=True)
        planned = self.cfg["harness"]["risk_levels"]["Critical"]
        for ax, col, ref, name, what in ((axes[0], "mean_predicted", t["observed"].iloc[0], "Average predicted probability", "observed"),
                                         (axes[1], "critical_share", planned, "Share of hours rated Critical", "planned")):
            ax.barh(range(len(t)), 100 * t[col], height=0.6, color=BLUE)
            for i, v in enumerate(100 * t[col]):
                ax.text(v + 1.2 * t[col].max(), i, f"{v:.0f}%", va="center", fontsize=7.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
            ax.axvline(100 * ref, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
            ax.set_yticks(range(len(t)), [names[k] for k in t.index])
            ax.set_xlim(0, 113 * t[col].max())
            _ax(ax, name, f"percent (dashed: {what}, {100 * ref:.0f}%)", grid="x")
            ax.tick_params(axis="y", length=0, labelcolor=INK)
        self.save(fig, "outage_level")

    def fig_cost(self):
        t = pd.read_csv(self.sel / "cost.csv").set_index("model")
        models = [m for m in LEARNED if m in t.index][::-1]
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.9), constrained_layout=True, sharey=True)
        for ax, col, name, unit in zip(axes, ("fit_seconds", "request_ms", "size_kb"),
                                       ("Training time", "One request (22 districts)", "Stored size"), ("s", "ms", "KB")):
            v = t.loc[models, col]
            ax.barh(range(len(models)), v, height=0.6, color=[STYLES[m][0] for m in models])
            for i, x in enumerate(v):
                ax.text(x + v.max() * 0.02, i, f"{x:,.0f} {unit}" if x >= 10 else f"{x:.1f} {unit}", va="center", fontsize=7.5)
            ax.set_xlim(0, v.max() * 1.3)
            ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
            _ax(ax, name, grid="")
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="y", length=0, labelcolor=INK)
        self.save(fig, "cost")

    def fig_importance(self):
        fig, panels = self.grid(5.2)
        for ax, (t, h) in panels:
            s = pd.read_csv(self.sel / task_name(t, h) / "shap_importance.csv").head(10)[::-1]
            ax.barh(range(len(s)), s["mean_abs_shap"], height=0.6, color=BLUE)
            ax.set_yticks(range(len(s)), s["feature"], fontsize=7.5)
            _ax(ax, title(t, h), "mean absolute SHAP value (log-odds)", grid="x")
            ax.tick_params(axis="y", length=0, labelcolor=INK)
        self.save(fig, "importance")

    # ------------------------------------------------------------------ explained: figures from the real data
    def _card(self, t, h):
        return read_json(self.cfg.paths.trained_models / f"xgboost_{task_name(t, h)}" / "card.json")

    def _frame(self, start, end, cols=None):
        """Feature rows of a local time range (inclusive), all districts."""
        tz = self.cfg["city"]["timezone"]
        a, b = (pd.Timestamp(x, tz=tz).tz_convert("UTC") for x in (start, end))
        return pd.read_parquet(self.cfg.paths.features / "district_hour.parquet", columns=cols,
                               filters=[("hour_utc", ">=", a), ("hour_utc", "<=", b)]).reset_index(drop=True)

    def fig_graph(self, center: int = 12):
        g = self._districts()
        d, adj = load_graph(self.cfg)
        pts = g.geometry.representative_point()
        hops = {center: 0}
        for step in range(1, len(d)):
            for u in [u for u, k in hops.items() if k == step - 1]:
                for v in np.array(d)[adj[d.index(u)] > 0]:
                    hops.setdefault(int(v), step)
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.2), constrained_layout=True)
        self._map(axes[0], g, {k: "#e4e9ef" for k in d})
        for t in list(axes[0].texts):
            t.remove()
        for i, u in enumerate(d):
            for j in range(i + 1, len(d)):
                if adj[i, j]:
                    axes[0].plot([pts[u].x, pts[d[j]].x], [pts[u].y, pts[d[j]].y], color=BLUE, linewidth=1.3)
        for u in d:
            axes[0].plot(pts[u].x, pts[u].y, "o", markersize=13, color=BLUE, markeredgecolor="white")
            axes[0].text(pts[u].x, pts[u].y, u, ha="center", va="center", fontsize=6.5, color="white")
        axes[0].set_title(f"The graph: {len(d)} districts, {int(adj.sum() / 2)} shared borders", loc="left", fontweight="bold")
        top = max(hops.values())
        ramp = ["#0e3d7e", "#2370cd", "#6aabf1", "#b6d5f8", "#dce9f8", "#eef4fb", "#f6f9fd"]
        self._map(axes[1], g, {u: ramp[min(hops[u], 6)] for u in d}, [u for u in d if hops[u] < 2])
        axes[1].set_title(f"Steps along the graph from district {center}", loc="left", fontweight="bold")
        axes[1].legend([plt.Rectangle((0, 0), 1, 1, color=ramp[k]) for k in range(top + 1)],
                       ["the district itself", "1 step", *(f"{k} steps" for k in range(2, top + 1))], loc="lower left")
        self.save(fig, "graph")

    def fig_historical(self):
        x = self._frame("2018-03-01 00:00", "2023-12-31 23:00", ["district", "hour_utc", "hour", "dow", "y_any_h1"])
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), constrained_layout=True, sharey=True)
        im = None
        for ax, d in zip(axes, (8, 5)):
            r = x[x["district"] == d].pivot_table(index="dow", columns="hour", values="y_any_h1", aggfunc="mean")
            im = ax.imshow(r.to_numpy(dtype=float), cmap=SEQ, vmin=0, vmax=0.9, aspect="auto")
            ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            ax.set_xticks(range(0, 24, 4))
            _ax(ax, f"District {d}", "local hour", grid="")
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
        cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01)
        cb.outline.set_visible(False)
        cb.set_label("share of hours with a crash")
        self.save(fig, "historical")

    def fig_logistic(self):
        fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), constrained_layout=True)
        z = np.linspace(-6, 6, 200)
        a.plot(z, 1 / (1 + np.exp(-z)), color=STYLES["logistic_regression"][0], linewidth=2.2)
        for q in (-2, 0, 2):
            v = 1 / (1 + np.exp(-q))
            a.plot(q, v, "o", color=INK, markersize=5)
            a.annotate(f"z = {q}: {v:.2f}", (q, v), (q + 0.4, v - 0.07), fontsize=8)
        _ax(a, "The sigmoid turns a sum into a probability", "z = bias + sum of weight x feature", "probability")
        c = self.table("logistic_regression", "any", 1, "coefficients").head(12)[::-1]
        b.barh(range(len(c)), c["coefficient"], height=0.6, color=np.where(c["coefficient"] > 0, BLUE, "#ec4647"))
        b.set_yticks(range(len(c)), c["feature"], fontsize=7.5)
        b.axvline(0, color=MUTED, linewidth=1)
        _ax(b, "The 12 largest weights (any crash, 1 h)", "weight (blue raises, red lowers the risk)", grid="x")
        b.tick_params(axis="y", length=0, labelcolor=INK)
        self.save(fig, "logistic")

    def fig_tree(self):
        """The first tree of the stored model, down to the third question."""
        m = load_model(self.cfg.paths.trained_models / "xgboost_any_h1")
        t = m.adapter.booster_[:1].trees_to_dataframe().set_index("ID")
        fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
        ax.set_xlim(0, 8)
        ax.set_ylim(-0.45, 3.45)
        ax.set_axis_off()

        def below(node):
            """Average output of the leaves below a node, and the training weight (sum of hessians) in them."""
            r = t.loc[node]
            if r["Feature"] == "Leaf":
                return r["Gain"], r["Cover"]
            (a, na), (b, nb) = below(r["Yes"]), below(r["No"])
            return (a * na + b * nb) / (na + nb), na + nb

        total = below("0-0")[1]

        def draw(node, x, level):
            r = t.loc[node]
            y = 3 - level
            leaf = r["Feature"] == "Leaf" or level == 3
            value, n = below(node)
            if leaf:
                text = f"{value:+.3f}\n({100 * n / total:.0f}%)"
                color = "#dbe9fb" if value > 0 else "#fbe0e0"
            else:
                text, color = f"{r['Feature']}\n< {r['Split']:.4g} ?", "white"
            w = 0.94 if leaf else 1.5
            ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.23), w, 0.46, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=color, edgecolor="#8a8a8a", linewidth=0.8, zorder=3))
            ax.text(x, y, text, ha="center", va="center", fontsize=6.8 if leaf else 7.4, zorder=4)
            if leaf:
                return
            dx = 2 / 2 ** level
            for child, side, word in ((r["Yes"], -1, "yes"), (r["No"], 1, "no")):
                ax.plot([x, x + side * dx], [y - 0.23, y - 0.77], color="#8a8a8a", linewidth=1, zorder=1)
                ax.text(x + side * dx * 0.5, y - 0.47, word, fontsize=7, color=MUTED, ha="center", va="center",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=2)
                draw(child, x + side * dx, level + 1)

        draw("0-0", 4.0, 0)
        self.save(fig, "tree")

    EXAMPLE = ("2025-10-17 16:00", 8)                                       # local hour and district of the example

    def fig_boosting(self):
        import xgboost as xgb

        from .harness.adapters import undo_class_weight
        from .harness.evaluate import binary_metrics
        a = load_model(self.cfg.paths.trained_models / "xgboost_any_h1").adapter
        when, d = self.EXAMPLE
        x = self._frame(when, when)
        night = self._frame("2025-10-14 04:00", "2025-10-14 04:00")
        rows = pd.concat([x[x["district"] == d], x[x["district"] == 5], night[night["district"] == 5]])
        steps = np.unique(np.r_[1:20, np.linspace(20, a.trees_, 40).astype(int)])
        dm = xgb.DMatrix(rows[a.features])
        p = np.array([undo_class_weight(a.booster_.predict(dm, iteration_range=(0, int(k))), a.w_) for k in steps])
        val = self._frame("2024-01-01 00:00", "2024-12-31 23:00")
        dv, y = xgb.DMatrix(val[a.features]), val["y_any_h1"].astype(int).to_numpy()
        few = np.unique(np.r_[1, 3, 5, 10, 20, 40, np.linspace(70, a.trees_, 8).astype(int)])
        score = [binary_metrics(y, a.booster_.predict(dv, iteration_range=(0, int(k))))["pr_auc"] for k in few]
        fig, (l, r) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), constrained_layout=True)
        for j, (name, line) in enumerate(((f"District {d}, Friday 16:00", "-"), ("District 5, Friday 16:00", "--"),
                                          ("District 5, Tuesday 04:00", ":"))):
            l.plot(steps, p[:, j], color=BLUE, linestyle=line, linewidth=1.8, label=name)
        l.set_ylim(0, 1)
        l.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86))
        _ax(l, "Each tree corrects the sum so far", "number of trees used", "predicted probability")
        r.plot(few, score, "-o", color=BLUE, linewidth=1.8, markersize=4.5)
        _ax(r, "More trees rank better, then it levels off", "number of trees used", "validation PR-AUC")
        self.save(fig, "boosting")

    def fig_shap(self):
        m = load_model(self.cfg.paths.trained_models / "xgboost_any_h1")
        when, d = self.EXAMPLE
        x = self._frame(when, when)
        x = x[x["district"] == d]
        c = m.adapter.explain(x).iloc[0]
        bias = c.pop("bias")
        top = c.abs().sort_values(ascending=False).index[:10]
        steps = [("Average of the model", bias, None), *((f, c[f], x[f].iloc[0]) for f in top),
                 (f"{len(c) - len(top)} other features", c.drop(top).sum(), None)]
        fig, ax = plt.subplots(figsize=(WIDTH, 3.6), constrained_layout=True)
        z = 0.0
        for i, (name, v, value) in enumerate(steps):
            y = len(steps) - 1 - i
            color = MUTED if i == 0 else BLUE if v > 0 else "#ec4647"
            ax.barh(y, v, left=z, height=0.6, color=color)
            ax.text(max(z, z + v) + 0.02, y, f"{v:+.2f}", va="center", fontsize=7.5)
            if i < len(steps) - 1:
                ax.plot([z + v, z + v], [y + 0.3, y - 1.3], color="#bbbbbb", linewidth=0.8)
            z += v
        labels = [n if v is None else f"{n} = {v:.4g}" for n, _, v in steps]
        ax.set_yticks(range(len(steps)), labels[::-1], fontsize=7.8)
        w, p = m.adapter.w_, float(m.predict(x)["p"].iloc[0])
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.margins(x=0.08)
        _ax(ax, f"District {d}, Friday 17 Oct 2025, 16:00: sum {z:.2f}, predicted probability {p:.2f}",
            "log-odds (class-weighted model)", grid="x")
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        self.save(fig, "shap_example")
        (self.sel / "example.json").write_text(json.dumps(
            {"hour_local": when, "district": d, "sum_log_odds": float(z), "class_weight": w,
             "p_weighted": float(1 / (1 + np.exp(-z))), "p": p, "level": m.predict(x)["level"].iloc[0], "crash_happened": int(x["y_any_h1"].iloc[0])}, indent=2))

    def fig_window(self):
        when, d = self.EXAMPLE
        end = pd.Timestamp(when)
        cols = {"hour": "Hour of day", "crash_lag1": "Crashes, last hour", "crash_24h": "Crashes, last 24 h",
                "neighbour_crash_24h": "Neighbours, last 24 h", "speed_lag1": "Traffic speed", "taxi_pickups_lag1": "Taxi pickups",
                "w_temperature_2m": "Temperature", "w_wind_gusts_10m": "Wind gusts"}
        x = self._frame(str(end - pd.Timedelta(hours=23)), when, ["district", "hour_utc", *cols])
        x = x[x["district"] == d]
        v = x[list(cols)].astype(float)
        z = ((v - v.mean()) / v.std()).T
        fig, ax = plt.subplots(figsize=(WIDTH, 2.3), constrained_layout=True)
        im = ax.imshow(z, cmap=DIV.reversed(), vmin=-2.5, vmax=2.5, aspect="auto")
        ax.set_yticks(range(len(cols)), cols.values())
        ax.set_xticks(range(0, 24, 3), [f"t-{23 - i}" if i < 23 else "t" for i in range(0, 24, 3)])
        ax.set_xticks(np.arange(-0.5, 24), minor=True)
        ax.set_yticks(np.arange(-0.5, len(cols)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"District {d}: the 24 hours up to Friday 16:00 (8 of 51 features)", loc="left", fontweight="bold")
        cb = fig.colorbar(im, ax=ax, pad=0.01)
        cb.outline.set_visible(False)
        cb.set_label("low to high")
        self.save(fig, "window")

    # ------------------------------------------------------------------ tables
    def tables(self):
        f4 = lambda v: f"{v:.4f}"  # noqa: E731
        f3 = lambda v: f"{v:.3f}"  # noqa: E731
        sign = lambda v: f"${v:+.4f}$"  # noqa: E731
        short = lambda t, h: f"{t}, {h} h"  # noqa: E731
        for t, h in self.tasks:
            rows = []
            best = max(self.run(m, t, h)["test"]["pr_auc"] for m in NAMES)
            for m in sorted(NAMES, key=lambda m: -self.run(m, t, h)["test"]["pr_auc"]):
                r = self.run(m, t, h)
                te, fo = r["test"], [f["pr_auc"] for f in r["folds"]]
                crit = next(x for x in r["levels_test"] if x["level"] == "Critical")
                v = f4(te["pr_auc"])
                rows.append([NAMES[m], rf"\textbf{{{v}}}" if te["pr_auc"] == best else v, f"{te['pr_auc_lift']:.2f}",
                             f4(te["roc_auc"]), f4(te["brier"]), f3(te["precision"]), f3(te["recall"]), f3(te["f1"]),
                             rf"{np.mean(fo):.4f} $\pm$ {np.std(fo):.4f}",
                             "--" if pd.isna(crit["crash_rate"]) else f3(crit["crash_rate"])])
            self.latex(f"results_{task_name(t, h)}", ["Model", "PR-AUC", "Lift", "ROC-AUC", "Brier", "Prec.", "Recall", "F1",
                                                      "PR-AUC, folds", "Critical"], rows, "lrrrrrrrrr")
        d = pd.read_csv(self.sel / "decision.csv")
        self.latex("decision", ["Task", "XGBoost", "Best deep model", "Gain", "95\\,\\% interval", "Needed", "Selected"],
                   [[short(r.target, r.horizon_h), f4(r.baseline_pr_auc), f"{NAMES[r.challenger]} {f4(r.challenger_pr_auc)}",
                     sign(r.gain), f"{sign(r.ci_low)} to {sign(r.ci_high)}", f"$+{r.required_gain:.2f}$",
                     rf"\textbf{{{NAMES[r.selected]}}}"] for r in d.itertuples()], "lrlrrrl")
        s = pd.read_csv(self.cfg.paths.harness / "significance.csv").set_index(["model", "target", "horizon_h"])
        rows = []
        for m in [*DEEP, "logistic_regression", "historical_rate"]:
            cells = [s.loc[(m, t, h)] for t, h in self.tasks]
            rows.append([NAMES[m], *(sign(c.difference) for c in cells)])
            rows.append(["", *(rf"{{\footnotesize {sign(c.ci_low)} to {sign(c.ci_high)}}}" for c in cells)])
        self.latex("gain", ["Model", *(short(t, h) for t, h in self.tasks)], rows, "lrrrr")
        rows, rules = [], []
        for t, h in self.tasks:
            rules.append(len(rows))
            for r in pd.read_csv(self.sel / task_name(t, h) / "levels_test.csv").set_index("level").loc[LEVELS].itertuples():
                rows.append([short(t, h) if r.Index == "Low" else "", r.Index, f"{r.no_crash:,}", f"{r.crash:,}",
                             f"{100 * r.crash_rate:.1f}\\,\\%", f"{r.lift:.2f}", f"{100 * r.share_rows:.1f}\\,\\%",
                             f"{100 * r.share_of_crashes:.1f}\\,\\%"])
        self.latex("levels", ["Task", "Level", "No crash", "Crash", "Crash rate", "Lift", "Share of rows",
                              "Share of crash hours"], rows, "llrrrrrr", tuple(rules[1:]))
        models = [*LEARNED, "historical_rate"]
        rows = []
        for dim, g, label in (("day_type", "weekday", "Weekday"), ("day_type", "weekend", "Weekend"),
                              ("weather", "dry", "Dry hour"), ("weather", "wet", "Wet hour")):
            rows.append([label, f3(self._groups("xgboost", dim, "base_rate")[g]), *(f3(self._groups(m, dim)[g]) for m in models)])
        brief = {**NAMES, "logistic_regression": "Log. regr.", "historical_rate": "Hist. rate"}
        self.latex("conditions", ["Any, 1 h", "No skill", *(brief[m] for m in models)], rows, "lrrrrrrr")
        seeds = pd.read_csv(self.cfg.paths.harness / "seeds.csv").set_index(["model", "seed"])["test_pr_auc"]
        rows = []
        for m in ("stgcn", "xgboost", "tgcn", "lstm"):
            v = [self.run(m, "any", 1)["test"]["pr_auc"], seeds[m, 1], seeds[m, 2]]
            rows.append([NAMES[m], *map(f4, v), f4(max(v) - min(v))])
        self.latex("seeds", ["Model", "Seed 0", "Seed 1", "Seed 2", "Spread"], rows, "lrrrr")
        rows = []
        for m in DEEP:
            q = pd.read_csv(self.cfg.paths.harness / "search" / f"{m}.csv")
            top = q.loc[q["val_pr_auc"].idxmax()]
            chosen = ", ".join(f"{k} {v}" for k, v in json.loads(top["setting"]).items()
                               if k not in ("epochs", "patience")).replace("_", " ")
            rows.append([NAMES[m], str(len(q)), f4(q["val_pr_auc"].min()), f4(q["val_pr_auc"].max()), chosen or "defaults"])
        self.latex("search", ["Model", "Settings tried", "Lowest", "Highest", "Best setting"], rows, "lrrrl")
        a = pd.read_csv(self.sel / "ablation.csv").set_index(["dropped", "target", "horizon_h"])
        self.latex("ablation", ["Without", "Features left", *(short(t, h) for t, h in self.tasks)],
                   [[name, str(int(a.loc[(g, *self.tasks[0]), "n_features"])),
                     *(sign(a.loc[(g, t, h), "test_change"]) + ("" if a.loc[(g, t, h), "ci_low"] <= 0 <= a.loc[(g, t, h), "ci_high"]
                                                                else r"\rlap{*}") for t, h in self.tasks)]
                    for g, name in GROUPS.items()], "lrrrrr")
        g = pd.read_csv(self.sel / "tgcn_gates.csv")
        self.latex("gates", ["Task", "Published code", "Corrected", "XGBoost", "Corr. minus XGBoost",
                             "95\\,\\% interval"],
                   [[short(r.target, r.horizon_h), f4(r.published_test), f4(r.corrected_test), f4(r.xgboost_test),
                     sign(r.gain), f"{sign(r.ci_low)} to {sign(r.ci_high)}"] for r in g.itertuples()], "lrrrrr")
        o, names = self._outage()
        o = o.set_index(["row", "target", "horizon_h"])
        cell = lambda r: f"{100 * r.mean_predicted:.0f}\\,\\% / {100 * r.critical_share:.0f}\\,\\%"  # noqa: E731
        rows = [[v, *(cell(o.loc[(k, t, h)]) for t, h in self.tasks)] for k, v in names.items()]
        rows.append(["Right values", *(f"{100 * o.loc[('everything on time', t, h), 'observed']:.0f}\\,\\% / 10\\,\\%"
                                        for t, h in self.tasks)])
        self.latex("outage", ["Situation", *(short(t, h) for t, h in self.tasks)], rows, "lrrrr", (len(rows) - 1,))
        live = o.xs(next(k for k in names if "|" in k)).join(o.xs("everything on time"), rsuffix="_ordinary")
        rows = []
        for t, h in self.tasks:
            r = live.loc[(t, h)]
            crit = [pd.read_csv(self.sel / f"{task_name(t, h)}{x}" / "levels_test.csv").set_index("level").loc["Critical"]
                    for x in ("", "_live")]
            rows.append([short(t, h), f4(r.test_pr_auc_ordinary), f4(r.test_pr_auc), sign(r.test_change),
                         f"{sign(r.ci_low)} to {sign(r.ci_high)}", f4(r.brier_ordinary), f4(r.brier),
                         *(f"{100 * c.crash_rate:.1f}\\,\\%" for c in crit)])
        self.latex("live", ["Task", "PR-AUC", "live", "Change", "95\\,\\% interval", "Brier", "live", "Critical", "live"],
                   rows, "lrrrrrrrr")
        c = pd.read_csv(self.sel / "cost.csv")
        self.latex("cost", ["Model", "Training, s", "One request, ms", "Stored size, KB", "Hours of input"],
                   [[NAMES[r.model], f"{r.fit_seconds:,.0f}", f"{r.request_ms:.1f}", f"{r.size_kb:,.0f}",
                     str(r.hours_of_input)] for r in c.itertuples()], "lrrrr")
        q = pd.concat([pd.read_csv(self.sel / f"stored_models{x}.csv") for x in ("", "_live")], ignore_index=True)
        self.latex("stored", ["Stored model", "Trees", "Size, KB", "Test PR-AUC", "Medium from", "High from",
                              "Critical from", "Alert from"],
                   [[rf"\texttt{{{r.name}}}".replace("_", r"\_"), str(r.trees), f"{r.size_kb:,}", f4(r.test_pr_auc),
                     f3(r.cut_Medium), f3(r.cut_High), f3(r.cut_Critical), f3(r.threshold)]
                    for r in q.itertuples(index=False)], "lrrrrrrr", (len(self.tasks),))

    def all(self) -> list[Path]:
        for k in dir(self):
            if k.startswith("fig_"):
                getattr(self, k)()
        self.tables()
        return self.files


def make_report(cfg: Config) -> list[Path]:
    return Report(cfg).all()
