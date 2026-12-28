# Dashboard

*Phase P10. Branch `dashboard` (on top of `api`). Status: complete, waiting for the owner's review.*

```bash
accident-risk serve        # first terminal: the API
accident-risk dashboard    # second terminal: http://127.0.0.1:8501
```

![Dashboard, past day](../../reports/figures/dashboard_past.png)

| Part | Content |
|---|---|
| Sidebar | date, start hour, length (1 or 3 hours), any crash or crashes with injuries, state of the data and models |
| Risk map | 22 districts, coloured Low (green) to Critical (red); a click opens a district |
| Ranking | all districts from highest to lowest risk |
| District | risk, level, weather, 48 hours before and 24 hours after, main reasons; for past hours also the observed crashes |

* The page gets everything from the API (`dashboard/client.py`) and does not load models or data itself.
  `ACCIDENT_RISK_API` sets another address. Proxy settings of the computer are ignored for this connection.
* The map needs no map service, so it also works without internet. The API still needs the weather forecast.
* All times are Chicago time.
* The design names Folium for the map. Plotly is used instead: one library for map and charts, clicks without an extra package.

**Limits.** Changing the district asks the API again (well under a second). There is no login.

**Code.** `src/accident_risk/dashboard/`: `app.py` (page), `charts.py` (figures), `client.py` (API). Tests: `test/test_dashboard.py`
runs the page against the real API code on a small synthetic city.
