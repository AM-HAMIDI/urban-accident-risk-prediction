"""Asks the running containers a few questions. Standard library only.

    python test/smoke.py [http://127.0.0.1:8000] [http://127.0.0.1:8501]
"""
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone


def get(url, body=None):
    r = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=90) as f:
        return f.read()


def main(api="http://127.0.0.1:8000", page="http://127.0.0.1:8501"):
    h = json.loads(get(f"{api}/health"))
    assert h["districts"] == 22 and len(h["models"]) == 4, h
    # ten days ago: answered from stored weather, so the test does not depend on the forecast service
    t = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat(timespec="minutes")
    for target in ("any", "injury"):
        for horizon in (1, 3):
            q = urllib.parse.urlencode({"time": t, "horizon": horizon, "target": target})
            rank = json.loads(get(f"{api}/ranking?{q}"))["ranking"]
            assert len(rank) == 22 and all(0 <= r["risk_score"] <= 1 for r in rank), rank
    first = json.loads(get(f"{api}/ranking?" + urllib.parse.urlencode({"time": t})))["ranking"][0]
    one = json.loads(get(f"{api}/predict", {"district": first["district"], "start_time": t}))
    assert one["risk_score"] == first["risk_score"] and len(one["reasons"]) == 5, one
    assert len(json.loads(get(f"{api}/risk-map?" + urllib.parse.urlencode({"time": t})))["features"]) == 22
    assert get(f"{page}/_stcore/health") == b"ok" and b"<title>" in get(page)
    print(f"ok: {h['status']}, crash data until {h['crash_data_until']}, problems: {h['problems']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
