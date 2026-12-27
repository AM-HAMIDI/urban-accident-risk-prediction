"""Streamlit page: map and ranking of all districts, and the details of one.

Start with ``accident-risk dashboard``. The address of the API is taken from ``ACCIDENT_RISK_API``."""
from __future__ import annotations

import os
from datetime import date

import pandas as pd
import streamlit as st

from accident_risk.dashboard import charts
from accident_risk.dashboard.client import Api, ApiError

api = Api(os.environ.get("ACCIDENT_RISK_API", "http://127.0.0.1:8000"))
TARGETS = {"any": "Any crash", "injury": "Crash with injuries"}
PLOT = {"displayModeBar": False, "scrollZoom": False}

st.set_page_config("Chicago accident risk", ":material/traffic:", layout="wide")
st.html("<style>.stMainBlockContainer {padding-top: 2.5rem; padding-bottom: 3rem}</style>")


@st.cache_data(ttl=60, show_spinner=False)
def get_health() -> dict:
    return api.health()


@st.cache_data(ttl=300, max_entries=300, show_spinner="Calculating the risk ...")
def get_map(*q) -> dict:
    return api.risk_map(*q)


@st.cache_data(ttl=300, max_entries=300, show_spinner=False)
def get_predict(*q) -> dict:
    return api.predict(*q)


@st.cache_data(ttl=300, max_entries=300, show_spinner=False)
def get_trend(*q) -> dict:
    return api.trend(*q)


def stop(exc: ApiError) -> None:
    st.error(str(exc), icon=":material/error:")
    st.button("Try again", on_click=st.cache_data.clear)
    st.stop()


def go_to(now: pd.Timestamp) -> None:
    st.session_state.day, st.session_state.hour = now.date(), now.hour


def pick_from_map() -> None:
    points = st.session_state.map.selection.points
    if points and points[0].get("customdata"):
        st.session_state.district = int(points[0]["customdata"][0])


try:
    health = get_health()
except ApiError as e:
    stop(e)

now = pd.Timestamp(health["time"])
if "day" not in st.session_state:
    go_to(now)

# ------------------------------------------------------------------ choices
with st.sidebar:
    st.header("Period")
    first, last = (date.fromisoformat(health[k][:10]) for k in ("answers_from", "answers_until"))
    st.date_input("Date", key="day", min_value=first, max_value=last)
    st.selectbox("Start hour", range(24), key="hour", format_func=lambda h: f"{h:02d}:00")
    st.button("Go to now", on_click=go_to, args=(now,), width="stretch")
    horizon = st.radio("Length", [1, 3], format_func=lambda h: f"{h} hour" + "s" * (h > 1), horizontal=True, key="horizon")
    target = st.radio("Predict", list(TARGETS), format_func=TARGETS.get, key="target")
    st.caption("All times are Chicago time.")
    with st.expander("Data and models"):
        st.markdown(f"""
- Crash data complete until **{health['crash_data_until'][:10]}**
- Weather observed until **{health['weather_observed_until'][:10]}**, then forecast
""")
        for m in health["models"]:
            st.caption(f"`{m['name']}`: PR-AUC {m['test_pr_auc']:.3f} on 2025, without skill {m['no_skill_pr_auc']:.3f}")

time = f"{st.session_state.day}T{st.session_state.hour:02d}:00"
query = (time, horizon, target)
try:
    answer = get_map(*query)
except ApiError as e:
    stop(e)
table = charts.ranking(answer)
if st.session_state.get("district") not in set(table["District"]):
    st.session_state.district = int(table["District"][0])

# ------------------------------------------------------------------ all districts
info = answer["properties"]
start, end = (pd.Timestamp(info[k]) for k in ("start_time", "end_time"))
st.title("Chicago accident risk")
st.markdown(f"**{TARGETS[target]}** in the period **{start:%A %d %B %Y, %H:%M} to {end:%H:%M}**, "
            f"with {info['data']['weather']} weather")
for w in info["data"]["warnings"]:
    st.warning(w, icon=":material/schedule:")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Risk map")
    st.plotly_chart(charts.risk_map(answer, st.session_state.district), key="map", on_select=pick_from_map,
                    selection_mode="points", config=PLOT, width="stretch")
    st.caption("Click a district for its details. The levels compare with a normal year: 10 % of all hours are Critical, "
               "20 % High, 30 % Medium and 40 % Low.")
with right:
    st.subheader("Ranking")
    st.dataframe(table.style.map(charts.level_style, subset=["Level"]), hide_index=True, height=560, width="stretch",
                 column_config={"Rank": st.column_config.NumberColumn(width=50),
                                "District": st.column_config.NumberColumn(width=60),
                                "Level": st.column_config.TextColumn(width=80),
                                "Risk": st.column_config.ProgressColumn(
                                    format="%.0f%%", min_value=0, max_value=100, color="#257de0",
                                    help="Probability of at least one crash in the period")})

# ------------------------------------------------------------------ one district
st.divider()
head, choice = st.columns([3, 1], vertical_alignment="bottom")
choice.selectbox("District", sorted(table["District"].tolist()), key="district")
district = st.session_state.district
head.subheader(f"District {district}")
try:
    one = get_predict(district, *query)
    hours = get_trend(district, *query, 48, 24)
except ApiError as e:
    stop(e)

rank = int(table.loc[table["District"] == district, "Rank"].iloc[0])
x = one["inputs"]


def number(v, unit: str, digits: int = 0) -> str:
    return "unknown" if v is None else f"{v:.{digits}f} {unit}"


for c, (label, value) in zip(st.columns(6), [
        ("Risk", f"{one['risk_score']:.0%}"), ("Level", one["level"]), ("Rank", f"{rank} of {len(table)}"),
        ("Temperature", number(x["temperature_c"], "°C")), ("Rain and snow", number(x["precipitation_mm"], "mm", 1)),
        ("Usual speed", number(x["usual_speed_mph"], "mph"))]):
    c.metric(label, value)

a, b = st.columns([3, 2], gap="large")
with a:
    st.markdown("**48 hours before and 24 hours after**")
    st.plotly_chart(charts.trend(hours, health["time"]), config=PLOT, width="stretch", key="trend")
    st.caption("Points have the colour of their risk level. The black line is the chosen hour. Observed crashes appear once "
               "the reports are complete.")
with b:
    st.markdown("**Main reasons**")
    st.plotly_chart(charts.reasons(one), config=PLOT, width="stretch", key="reasons")
    st.caption("Compared with an average district and hour. The model learned these from past data; they are not proven causes. "
               f"Newest complete week: {x['crashes_per_day_last_known_week']:.1f} crashes a day.")
