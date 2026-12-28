"""Plotly figures of the dashboard. Every function takes an answer of the API and returns a figure or a table."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shapely.geometry import MultiPolygon, mapping, shape
from shapely.geometry.polygon import orient

LEVELS = ["Low", "Medium", "High", "Critical"]
COLORS = {"Low": "#0aac23", "Medium": "#fbb315", "High": "#f18a59", "Critical": "#dc3c3d"}
INK, MUTED, GRID, BLUE, RED = "#191919", "#666666", "#e6e6e6", "#257de0", "#ec4647"
BASE = {"paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)", "font": {"color": INK, "size": 13},
        "margin": {"l": 0, "r": 0, "t": 8, "b": 0}, "hoverlabel": {"bgcolor": "white", "font": {"color": INK}}}


def _clockwise(geometry: dict) -> dict:
    """Plotly draws a ring in the other direction as the whole globe without the district."""
    g = shape(geometry)
    parts = g.geoms if isinstance(g, MultiPolygon) else [g]
    return mapping(MultiPolygon([orient(p, -1.0) for p in parts]))


def risk_map(answer: dict, selected: int | None = None) -> go.Figure:
    geo = {"type": "FeatureCollection",
           "features": [{**f, "geometry": _clockwise(f["geometry"])} for f in answer["features"]]}
    fig = go.Figure()
    for level in LEVELS:                                                   # one trace per level gives a legend
        rows = [f["properties"] for f in geo["features"] if f["properties"]["level"] == level]
        d = [r["district"] for r in rows]
        fig.add_trace(go.Choropleth(
            geojson=geo, featureidkey="id", locations=d, z=[1] * len(d), name=level, showscale=False, showlegend=True,
            colorscale=[[0, COLORS[level]], [1, COLORS[level]]],
            marker={"line": {"color": "white", "width": 1.2}},
            customdata=[[r["district"], r["risk_score"], r["rank"]] for r in rows],
            hovertemplate="<b>District %{customdata[0]}</b><br>risk %{customdata[1]:.0%}, " + level
                          + "<br>rank %{customdata[2]} of " + str(len(geo["features"])) + "<extra></extra>"))
    for f in geo["features"]:
        if f["id"] == selected:                                            # on top of the neighbours
            for ring in f["geometry"]["coordinates"]:
                lon, lat = zip(*ring[0])
                fig.add_trace(go.Scattergeo(lon=lon, lat=lat, mode="lines", line={"color": INK, "width": 3},
                                            hoverinfo="skip", showlegend=False))
    points = [(f["id"], shape(f["geometry"]).representative_point()) for f in geo["features"]]
    fig.add_trace(go.Scattergeo(lon=[p.x for _, p in points], lat=[p.y for _, p in points], text=[str(d) for d, _ in points],
                                mode="text", textfont={"size": 12, "color": INK}, hoverinfo="skip", showlegend=False))
    fig.update_geos(visible=False, fitbounds="geojson", projection_type="mercator", bgcolor="rgba(0,0,0,0)")
    fig.update_layout(**BASE, height=560, dragmode=False, clickmode="event+select",
                      legend={"orientation": "h", "y": 0, "x": 0.5, "xanchor": "center", "itemclick": False,
                              "itemdoubleclick": False})
    fig.update_traces(selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
                      selector={"type": "choropleth"})
    return fig


def ranking(answer: dict) -> pd.DataFrame:
    rows = sorted((f["properties"] for f in answer["features"]), key=lambda r: r["rank"])
    return pd.DataFrame({"Rank": [r["rank"] for r in rows], "District": [r["district"] for r in rows],
                         "Risk": [100 * r["risk_score"] for r in rows], "Level": [r["level"] for r in rows]})


def level_style(level: str) -> str:
    return f"background-color: {COLORS[level]}; color: {'white' if level == 'Critical' else INK}"


def trend(answer: dict, now: str) -> go.Figure:
    p = pd.DataFrame(answer["points"])
    # local wall-clock times, as in the rest of the page
    p["t"] = [pd.Timestamp(t).tz_localize(None) for t in p["time"]]
    at, today = (pd.Timestamp(t).tz_localize(None) for t in (answer["start_time"], now))
    seen = p["observed_crashes"].notna().any()
    fig = make_subplots(rows=2 if seen else 1, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        row_heights=[0.7, 0.3] if seen else [1])
    fig.add_trace(go.Scatter(x=p["t"], y=p["risk_score"], mode="lines+markers", name="Risk", showlegend=False,
                             line={"color": "#9a9a9a", "width": 1.5},
                             marker={"size": 8, "color": [COLORS[v] for v in p["level"]], "line": {"color": "white", "width": 1}},
                             customdata=p["level"], hovertemplate="%{x|%a %d %b, %H:%M}<br>risk %{y:.0%}, %{customdata}<extra></extra>"),
                  row=1, col=1)
    if seen:
        fig.add_trace(go.Bar(x=p["t"], y=p["observed_crashes"], marker={"color": BLUE}, showlegend=False,
                             hovertemplate="%{x|%a %d %b, %H:%M}<br>%{y} crashes<extra></extra>"), row=2, col=1)
        fig.update_yaxes(title_text="Observed", rangemode="tozero", tickformat="d", nticks=4, row=2, col=1)
    fig.add_vline(x=at, line={"color": INK, "width": 1.5})
    if p["t"].min() <= today <= p["t"].max() and abs(today - at) >= pd.Timedelta(hours=1):
        fig.add_vline(x=today, line={"color": MUTED, "width": 1.5, "dash": "dash"})
        fig.add_annotation(x=today, y=1, yref="paper", text="now", showarrow=False, xanchor="left", font={"color": MUTED})
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text="Risk", tickformat=".0%", range=[0, max(0.05, 1.12 * p["risk_score"].max())], row=1, col=1)
    fig.update_xaxes(showgrid=False, tickformat="%a %d %b\n%H:%M")
    fig.update_layout(**{**BASE, "margin": {"l": 0, "r": 0, "t": 16, "b": 0}}, height=400 if seen else 320, bargap=0.2)
    return fig


def reasons(answer: dict) -> go.Figure:
    r = answer["reasons"][::-1]
    x = [v["effect"] for v in r]
    fig = go.Figure(go.Bar(x=x, y=[v["factor"][0].upper() + v["factor"][1:] for v in r], orientation="h",
                           marker={"color": [RED if v > 0 else BLUE for v in x]}, width=0.55,
                           hovertemplate="%{y}<br>%{x:+.2f} log-odds<extra></extra>"))
    span = max(map(abs, x)) or 1
    fig.update_xaxes(range=[-1.05 * span, 1.05 * span], visible=False)
    fig.update_yaxes(automargin=True, ticksuffix="  ")
    for side, text in ((0.48, "lowers the risk"), (0.52, "raises the risk")):
        fig.add_annotation(x=side, xref="paper", xanchor="right" if side < 0.5 else "left", y=1, yref="paper", yanchor="bottom",
                           text=text, showarrow=False, font={"color": MUTED})
    fig.add_vline(x=0, line={"color": MUTED, "width": 1})
    fig.update_layout(**{**BASE, "margin": {"l": 0, "r": 0, "t": 28, "b": 0}}, height=290, showlegend=False)
    return fig
