"""Visual report of the clean datasets: PNG figures + reports/data_report.html.

Each figure is drawn only when its clean file exists, so the report can be regenerated after any
partial update.  Colours: the first three slots of a CVD-validated categorical palette, one blue
sequential ramp for magnitudes, light recessive grid, one y-axis per chart.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .common import LOG, Config, iso, read_json, utcnow  # noqa: E402

S1, S2, S3 = "#257de0", "#f47230", "#00b894"           # categorical slots 1-3
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "lines.linewidth": 1.6, "legend.frameon": False,
    "figure.dpi": 110,
})


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _note(ax, text):
    ax.text(0, -0.16, text, transform=ax.transAxes, color=TEXT2, fontsize=8, va="top")


def _districts(clean: Path):
    import geopandas as gpd
    return gpd.read_parquet(clean / "districts.parquet")


def _draw_districts(ax, d, labels=True):
    d.boundary.plot(ax=ax, color="#555555", linewidth=0.6)
    if labels:
        for _, r in d.iterrows():
            ax.annotate(str(r["district"]), (r["centroid_lon"], r["centroid_lat"]), ha="center", va="center",
                        fontsize=7, color=TEXT, fontweight="bold")
    ax.set_aspect(1 / np.cos(np.radians(41.85)))
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------------------- figures


def fig_districts(clean, out):
    d = _districts(clean)
    a = pd.read_parquet(clean / "district_adjacency.parquet")
    fig, ax = plt.subplots(figsize=(6, 7.5))
    d.plot(ax=ax, column="area_km2", cmap=BLUES, alpha=0.55, legend=True,
           legend_kwds={"label": "area (km²)", "shrink": 0.5})
    pos = d.set_index("district")[["centroid_lon", "centroid_lat"]]
    for x, y in a[a["district"] < a["neighbour"]][["district", "neighbour"]].itertuples(index=False):
        ax.plot(*zip(pos.loc[x], pos.loc[y]), color=S2, linewidth=0.8, alpha=0.8, zorder=2)
    _draw_districts(ax, d)
    ax.set_title(f"{len(d)} police districts and shared-border adjacency")
    return _save(fig, out / "01_districts.png")


def fig_crash_map(clean, out):
    c = pd.read_parquet(clean / "crashes.parquet", columns=["latitude", "longitude", "geo_valid", "in_study_period"])
    c = c[c["geo_valid"] & c["in_study_period"]]
    d = _districts(clean)
    fig, ax = plt.subplots(figsize=(6, 7.5))
    hb = ax.hexbin(c["longitude"], c["latitude"], gridsize=110, bins="log", cmap=BLUES, mincnt=1, linewidths=0)
    fig.colorbar(hb, ax=ax, shrink=0.5, label="crashes per cell (log)")
    _draw_districts(ax, d)
    ax.set_title(f"Crash density, study period ({len(c):,} geolocated crashes)")
    return _save(fig, out / "02_crash_density_map.png")


def fig_crash_monthly(clean, out, tz):
    c = pd.read_parquet(clean / "crashes.parquet", columns=["crash_ts_utc", "injury_crash"])
    m = c.set_index(c["crash_ts_utc"].dt.tz_convert(tz).dt.tz_localize(None)).resample("MS").agg(
        all=("injury_crash", "size"), injury=("injury_crash", "sum"))
    m = m.iloc[:-1] if len(m) > 1 else m  # current month is incomplete
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(m.index, m["all"], color=S1, label="all crashes")
    ax.plot(m.index, m["injury"], color=S2, label="injury crashes")
    for col, color in (("all", S1), ("injury", S2)):
        ax.annotate(col, (m.index[-1], m[col].iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    color=TEXT, fontsize=8, va="center")
    ax.legend(loc="upper left", ncol=2)
    ax.set_ylabel("crashes per month")
    ax.set_ylim(0)
    ax.set_title("Crashes per month (Chicago, citywide)")
    return _save(fig, out / "03_crashes_per_month.png")


def fig_crash_hour_weekday(clean, out):
    c = pd.read_parquet(clean / "crashes.parquet", columns=["crash_hour", "crash_day_of_week", "in_study_period"])
    c = c[c["in_study_period"]]
    t = c.groupby(["crash_day_of_week", "crash_hour"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(t.to_numpy(), aspect="auto", cmap=BLUES)
    ax.set_yticks(range(7), ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("local hour")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="crashes")
    ax.set_title("Crashes by weekday and hour of day (study period)")
    return _save(fig, out / "04_crashes_hour_weekday.png")


def fig_crash_district(clean, out):
    c = pd.read_parquet(clean / "crashes.parquet", columns=["district", "injury_crash", "in_study_period"])
    c = c[c["in_study_period"] & c["district"].notna()]
    g = c.groupby("district").agg(n=("injury_crash", "size"), inj=("injury_crash", "mean")).sort_values("n")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(g))
    ax.bar(x, g["n"], color=S1, width=0.75)
    ax.set_xticks(x, [str(int(i)) for i in g.index])
    ax.set_xlabel("district")
    ax.set_ylabel("crashes")
    for i, (n, inj) in enumerate(zip(g["n"], g["inj"])):
        ax.annotate(f"{inj:.0%}", (i, n), xytext=(0, 2), textcoords="offset points", ha="center",
                    fontsize=7, color=TEXT2)
    ax.set_title("Crashes per district, study period (label = injury share)")
    return _save(fig, out / "05_crashes_per_district.png")


def fig_crash_missing(clean, out):
    c = pd.read_parquet(clean / "crashes.parquet")
    miss = c.isna().mean().sort_values()
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.22 * len(miss))))
    ax.barh(miss.index, miss.to_numpy() * 100, color=S1, height=0.7)
    for i, v in enumerate(miss.to_numpy() * 100):
        ax.annotate(f"{v:.1f}%", (v, i), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=7, color=TEXT2)
    ax.set_xlabel("% missing after cleaning")
    ax.set_xlim(0, 110)
    ax.set_title("Crashes: missing values per column")
    return _save(fig, out / "06_crashes_missing.png")


def fig_roads(clean, out):
    import geopandas as gpd
    e = gpd.read_parquet(clean / "roads_edges.parquet", columns=["highway", "geometry"])
    d = _districts(clean)
    major = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"}
    mid = {"secondary", "secondary_link", "tertiary", "tertiary_link"}
    fig, ax = plt.subplots(figsize=(6, 7.5))
    for subset, color, lw, label in (
            (e[~e["highway"].isin(major | mid)], "#b8b8b8", 0.15, "residential / other"),
            (e[e["highway"].isin(mid)], S3, 0.5, "secondary / tertiary"),
            (e[e["highway"].isin(major)], S2, 0.9, "motorway / trunk / primary")):
        subset.plot(ax=ax, color=color, linewidth=lw, label=label)
    _draw_districts(ax, d, labels=False)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"OSM drivable network ({len(e):,} edges)")
    return _save(fig, out / "07_road_network.png")


def fig_traffic(clean, out):
    t = pd.read_parquet(clean / "traffic_region_hour.parquet", columns=["hour_utc", "speed", "was_imputed"])
    obs = t[t["was_imputed"] == 0].set_index("hour_utc")["speed"].resample("W").mean()
    imp = t.set_index("hour_utc")["was_imputed"].resample("W").mean() * 100
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, height_ratios=[2, 1])
    axes[0].plot(obs.index, obs, color=S1)
    axes[0].set_ylabel("mph")
    axes[0].set_title("Traffic Tracker: weekly mean observed speed, all regions")
    axes[1].fill_between(imp.index, imp, color=S2, alpha=0.8, linewidth=0)
    axes[1].set_ylabel("% imputed")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Share of region-hours imputed (no valid observation)", fontsize=10)
    return _save(fig, out / "08_traffic_speed.png")


def fig_taxi(clean, out, tz):
    t = pd.read_parquet(clean / "taxi_area_hour.parquet", columns=["hour_utc", "pickups"])
    s = t.groupby("hour_utc")["pickups"].sum()
    s.index = s.index.tz_convert(tz)
    daily = s.resample("D").sum()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily.index, daily, color="#84b9f3", linewidth=0.6, label="daily")
    ax.plot(daily.index, daily.rolling(28, center=True).mean(), color=S1, label="28-day mean")
    ax.legend(loc="upper right")
    ax.set_ylabel("taxi pick-ups per day")
    ax.set_ylim(0)
    ax.set_title("Taxi pick-ups inside Chicago community areas")
    return _save(fig, out / "09_taxi_pickups.png")


def fig_weather(clean, out, tz):
    w = pd.read_parquet(clean / "weather_district_hour.parquet",
                        columns=["hour_utc", "temperature_2m", "precipitation", "snowfall"])
    g = w.groupby("hour_utc").mean()
    g.index = g.index.tz_convert(tz)
    daily = g.resample("D").agg({"temperature_2m": "mean", "precipitation": "sum", "snowfall": "sum"})
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    axes[0].plot(daily.index, daily["temperature_2m"], color=S2, linewidth=0.7)
    axes[0].set_ylabel("°C")
    axes[0].set_title("Weather (ERA5), mean over the 22 district centroids: daily temperature")
    axes[1].bar(daily.index, daily["precipitation"], color=S1, width=1.0)
    axes[1].set_ylabel("mm/day")
    axes[1].set_title("Daily precipitation", fontsize=10)
    axes[2].bar(daily.index, daily["snowfall"], color=S3, width=1.0)
    axes[2].set_ylabel("cm/day")
    axes[2].set_title("Daily snowfall", fontsize=10)
    return _save(fig, out / "10_weather.png")


def fig_coverage(clean, out):
    spans = {}
    specs = {"crashes": ("crashes.parquet", "crash_ts_utc"), "traffic": ("traffic_region_hour.parquet", "hour_utc"),
             "taxi": ("taxi_area_hour.parquet", "hour_utc"), "weather": ("weather_district_hour.parquet", "hour_utc")}
    for name, (f, col) in specs.items():
        if (clean / f).exists():
            s = pd.read_parquet(clean / f, columns=[col])[col]
            spans[name] = (s.min().tz_convert(None), s.max().tz_convert(None))
    if not spans:
        return None
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(spans) + 1.2))
    for i, (name, (a, b)) in enumerate(spans.items()):
        ax.barh(i, (b - a).days, left=a, color=S1, height=0.5)
        ax.annotate(f"{a:%Y-%m-%d} → {b:%Y-%m-%d}", (b, i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(range(len(spans)), list(spans))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Time coverage of the clean datasets (UTC)")
    lim = ax.get_xlim()
    ax.set_xlim(lim[0], lim[1] + (lim[1] - lim[0]) * 0.18)
    return _save(fig, out / "00_coverage.png")


# --------------------------------------------------------------------------- report


def make_report(cfg: Config) -> Path:
    paths = cfg.paths
    clean, out = paths.clean, paths.figures
    out.mkdir(parents=True, exist_ok=True)
    tz = cfg["city"]["timezone"]
    jobs = [
        ("coverage", [], lambda: fig_coverage(clean, out)),
        ("districts", ["districts.parquet"], lambda: fig_districts(clean, out)),
        ("crash map", ["crashes.parquet", "districts.parquet"], lambda: fig_crash_map(clean, out)),
        ("crashes/month", ["crashes.parquet"], lambda: fig_crash_monthly(clean, out, tz)),
        ("crashes hour x weekday", ["crashes.parquet"], lambda: fig_crash_hour_weekday(clean, out)),
        ("crashes/district", ["crashes.parquet"], lambda: fig_crash_district(clean, out)),
        ("crash missing values", ["crashes.parquet"], lambda: fig_crash_missing(clean, out)),
        ("roads", ["roads_edges.parquet"], lambda: fig_roads(clean, out)),
        ("traffic", ["traffic_region_hour.parquet"], lambda: fig_traffic(clean, out)),
        ("taxi", ["taxi_area_hour.parquet"], lambda: fig_taxi(clean, out, tz)),
        ("weather", ["weather_district_hour.parquet"], lambda: fig_weather(clean, out, tz)),
    ]
    for name, needs, fn in jobs:
        if all((clean / f).exists() for f in needs):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 – one broken figure must not stop the report
                LOG.error("figure %s failed: %s", name, exc)
    return write_html(cfg)


def write_html(cfg: Config) -> Path:
    paths = cfg.paths
    report_dir = paths.reports.parent
    q = read_json(paths.reports / "quality_report.json", {"sources": {}})
    m = read_json(paths.clean / "manifest.json", {"sources": {}})
    rel = lambda p: p.relative_to(report_dir).as_posix()  # noqa: E731
    parts = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Dataset Report</title>
<style>
:root{{--bg:#fff;--fg:#191919;--muted:#666;--line:#e6e6e6;--accent:#257de0}}
@media (prefers-color-scheme:dark){{:root{{--bg:#191919;--fg:#efefef;--muted:#9c9c9c;--line:#333;--accent:#338ced}}
img{{background:#fff;border-radius:6px}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:16px}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid var(--line);padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;margin:6px 0 12px}}
td,th{{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}} .muted{{color:var(--muted)}}
img{{max-width:100%;height:auto;margin:8px 0}} .warn{{color:#b5462b}}
.scroll{{overflow-x:auto}}
</style></head><body>
<h1>Dataset report</h1><p class="muted">Generated {iso(utcnow())} &middot; clean versions from <code>dataset/clean/manifest.json</code></p>
<h2>Versions</h2><div class="scroll"><table><tr><th>Source</th><th>Version</th><th>Upstream version</th><th>Fetched</th><th>Files (rows)</th></tr>"""]
    for name, e in m.get("sources", {}).items():
        files = "<br>".join(f"{html.escape(f['file'])} ({f.get('rows') or 0:,})" for f in e["files"])
        parts.append(f"<tr><td>{name}</td><td class='n'>v{e['version']}</td><td>{html.escape(str(e['upstream_version']))}</td>"
                     f"<td>{html.escape(str(e['fetched_at']))}</td><td>{files}</td></tr>")
    parts.append("</table></div><h2>Figures</h2>")
    for f in sorted(paths.figures.glob("*.png")):
        parts.append(f"<figure><img src='{rel(f)}' alt='{html.escape(f.stem)}' loading='lazy'></figure>")
    parts.append("<h2>Verification and cleaning rules</h2>")
    for name, s in q.get("sources", {}).items():
        parts.append(f"<h3>{name}</h3><p>rows in <b>{s['rows_in']:,}</b> &rarr; rows out <b>{s['rows_out']:,}</b></p>"
                     "<div class='scroll'><table><tr><th>Rule</th><th>Action</th><th>Rows</th><th>Detail</th></tr>")
        for r in s["rules"]:
            parts.append(f"<tr><td>{html.escape(r['rule'])}</td><td>{r['action']}</td><td class='n'>{r['rows']:,}</td>"
                         f"<td class='muted'>{html.escape(r['detail'])}</td></tr>")
        parts.append("</table></div>")
        if s.get("stats"):
            parts.append("<p class='muted'>" + html.escape(json.dumps(s["stats"], default=str)) + "</p>")
        for w in s.get("warnings", []):
            parts.append(f"<p class='warn'>warning: {html.escape(w)}</p>")
    parts.append("</body></html>")
    path = report_dir / "data_report.html"
    path.write_text("\n".join(parts))
    LOG.info("report written to %s", path)
    return path
