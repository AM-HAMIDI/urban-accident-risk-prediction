"""Phase 1 – acquisition of the five source groups from their upstream APIs.

Every source implements the same interface:

* ``remote_version()`` – the upstream version stamp (ISO string) used by the updater.
* ``fetch(dest, previous=None, force=False)`` – write a raw snapshot into ``dest`` and return its
  manifest.  Chunked sources (traffic, taxi, weather) reuse chunk files that already exist in
  ``dest`` (resumable download) and can seed ``dest`` from a ``previous`` snapshot, re-downloading
  only the trailing months (incremental update).

Large tables are aggregated on the server with SoQL so only district-hour resolution is moved.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .common import LOG, Config, Http, file_entries, iso, utcnow, write_json

# --------------------------------------------------------------------------- Socrata helpers


class Socrata:
    def __init__(self, cfg: Config):
        s = cfg["socrata"]
        self.domain = s["domain"]
        token = os.environ.get(s.get("app_token_env", ""), "")
        headers = {"X-App-Token": token} if token else None
        self.http = Http(retries=s["retries"], timeout=s["timeout_s"], headers=headers)
        self.parallel = s.get("parallel_requests", 4)

    def metadata(self, dataset_id: str) -> dict:
        return self.http.get(f"https://{self.domain}/api/views/{dataset_id}.json").json()

    def rows_updated_at(self, dataset_id: str) -> str:
        ts = self.metadata(dataset_id).get("rowsUpdatedAt")
        return iso(datetime.fromtimestamp(ts, timezone.utc)) if ts else "unknown"

    def query(self, dataset_id: str, params: dict, page: int = 50000) -> list[dict]:
        """Run a SoQL query, paging with $limit/$offset (params must contain an $order)."""
        url = f"https://{self.domain}/resource/{dataset_id}.json"
        rows: list[dict] = []
        offset = 0
        while True:
            batch = self.http.get(url, params={**params, "$limit": page, "$offset": offset}).json()
            if isinstance(batch, dict):  # error payload
                raise RuntimeError(f"SoQL error on {dataset_id}: {batch}")
            rows.extend(batch)
            if len(batch) < page:
                return rows
            offset += page

    def geojson(self, dataset_id: str, dest: Path) -> Path:
        url = f"https://{self.domain}/resource/{dataset_id}.geojson"
        return self.http.download(url, dest, params={"$limit": 100000})

    def export_csv(self, dataset_id: str, dest: Path) -> Path:
        # the older /api/views/<id>/rows.csv was switched off by the portal in December 2026 (410 Gone)
        url = f"https://{self.domain}/api/v3/views/{dataset_id}/export.csv"
        return self.http.download(url, dest, params={"accessType": "DOWNLOAD"})


def month_starts(start: date, end: date) -> list[date]:
    out, d = [], date(start.year, start.month, 1)
    while d <= end:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


def next_month(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def write_rows_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def seed_from_previous(dest: Path, previous: Path | None, keep: callable) -> int:
    """Copy chunk files from the previous snapshot that ``keep(name)`` accepts."""
    if not previous or not previous.exists() or previous.resolve() == dest.resolve():
        return 0
    n = 0
    for f in previous.iterdir():
        if f.is_file() and f.name != "manifest.json" and keep(f.name) and not (dest / f.name).exists():
            try:
                os.link(f, dest / f.name)
            except OSError:
                shutil.copy2(f, dest / f.name)
            n += 1
    return n


def chunk_month(name: str) -> date | None:
    m = re.search(r"(\d{4})-(\d{2})", name)
    return date(int(m.group(1)), int(m.group(2)), 1) if m else None


def tail_cutoff(months: int, today: date | None = None) -> date:
    """First month that must be re-downloaded on an update."""
    d = today or utcnow().date()
    d = date(d.year, d.month, 1)
    for _ in range(months):
        d = date(d.year - (d.month == 1), (d.month - 2) % 12 + 1, 1)
    return d


# --------------------------------------------------------------------------- base


class Source:
    name: str = ""
    depends_on: tuple[str, ...] = ()

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.scfg = cfg.source(self.name)

    def remote_version(self) -> str:
        raise NotImplementedError

    def fetch(self, dest: Path, previous: Path | None = None, force: bool = False) -> dict:
        raise NotImplementedError

    # helpers
    def _manifest(self, dest: Path, version: str, details: dict | None = None) -> dict:
        m = {
            "source": self.name,
            "upstream_version": version,
            "fetched_at": iso(utcnow()),
            "details": details or {},
            "files": file_entries(dest),
        }
        write_json(dest / "manifest.json", m)
        return m

    @property
    def study_start(self) -> date:
        return date.fromisoformat(self.cfg["study_period"]["start"])

    @property
    def study_end(self) -> date:
        end = self.cfg["study_period"].get("end")
        return date.fromisoformat(end) if end else utcnow().date()


# --------------------------------------------------------------------------- 1 crashes


class CrashesSource(Source):
    name = "crashes"

    def remote_version(self) -> str:
        return Socrata(self.cfg).rows_updated_at(self.scfg["dataset_id"])

    def _local_seed(self) -> Path | None:
        pattern = str(self.cfg.paths.root / self.scfg["local_seed_glob"])
        files = sorted(glob.glob(pattern))
        return Path(files[-1]) if files else None

    def fetch(self, dest: Path, previous: Path | None = None, force: bool = False) -> dict:
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / "crashes.csv"
        seed = self._local_seed()
        if not force and previous is None and seed is not None:
            # Register the export already in the project instead of downloading 700 MB again.
            if not target.exists():
                try:
                    os.link(seed, target)
                except OSError:
                    shutil.copy2(seed, target)
            m = re.search(r"(\d{8})", seed.name)
            version = (iso(datetime.strptime(m.group(1), "%Y%m%d").replace(tzinfo=timezone.utc))
                       if m else iso(datetime.fromtimestamp(seed.stat().st_mtime, timezone.utc)))
            LOG.info("crashes: registered local export %s (version %s)", seed.name, version)
            return self._manifest(dest, version, {"origin": "local_seed", "seed_file": seed.name})
        soc = Socrata(self.cfg)
        version = soc.rows_updated_at(self.scfg["dataset_id"])
        LOG.info("crashes: downloading full export of %s (upstream %s)", self.scfg["dataset_id"], version)
        soc.export_csv(self.scfg["dataset_id"], target)
        return self._manifest(dest, version, {"origin": "socrata_export", "dataset_id": self.scfg["dataset_id"]})


# --------------------------------------------------------------------------- 2 boundaries


class BoundariesSource(Source):
    name = "boundaries"
    FILES = {"districts": "districts_id", "beats": "beats_id", "community_areas": "community_areas_id"}

    def remote_version(self) -> str:
        soc = Socrata(self.cfg)
        return max(soc.rows_updated_at(self.scfg[k]) for k in self.FILES.values())

    def fetch(self, dest: Path, previous: Path | None = None, force: bool = False) -> dict:
        dest.mkdir(parents=True, exist_ok=True)
        soc = Socrata(self.cfg)
        version = self.remote_version()
        for fname, key in self.FILES.items():
            LOG.info("boundaries: downloading %s (%s)", fname, self.scfg[key])
            soc.geojson(self.scfg[key], dest / f"{fname}.geojson")
        return self._manifest(dest, version, {k: self.scfg[v] for k, v in self.FILES.items()})


# --------------------------------------------------------------------------- 3 roads


class RoadsSource(Source):
    name = "roads"
    depends_on = ("boundaries",)

    def remote_version(self) -> str:
        try:
            txt = Http(retries=2, timeout=60).get("https://overpass-api.de/api/timestamp").text.strip()
            return iso(datetime.fromisoformat(txt.replace("Z", "+00:00")))
        except Exception as exc:  # noqa: BLE001 – the stamp is advisory, the period decides
            LOG.warning("roads: Overpass timestamp unavailable (%s)", exc)
            return iso(utcnow())

    def fetch(self, dest: Path, previous: Path | None = None, force: bool = False) -> dict:
        import geopandas as gpd
        import osmnx as ox

        dest.mkdir(parents=True, exist_ok=True)
        districts = gpd.read_parquet(self.cfg.paths.clean / "districts.parquet")
        crs = self.cfg["city"]["projected_crs"]
        polygon = (districts.to_crs(crs).union_all().buffer(self.cfg["city"]["boundary_buffer_m"]))
        polygon = gpd.GeoSeries([polygon], crs=crs).to_crs(4326).iloc[0]
        version = self.remote_version()
        ox.settings.use_cache = False
        ox.settings.requests_timeout = 600
        LOG.info("roads: downloading OSM '%s' network inside the city polygon", self.scfg["network_type"])
        g = ox.graph_from_polygon(polygon, network_type=self.scfg["network_type"], retain_all=False)
        ox.save_graphml(g, dest / "roads.graphml")
        return self._manifest(dest, version, {"network_type": self.scfg["network_type"],
                                              "nodes": g.number_of_nodes(), "edges": g.number_of_edges()})


# --------------------------------------------------------------------------- chunked Socrata sources


def month_windows(month: date, parts: int) -> list[tuple[date, date]]:
    """Split a month into ``parts`` windows (days 1-7, 8-14, 15-21, 22-end for parts=4)."""
    end = next_month(month)
    if parts <= 1:
        return [(month, end)]
    cuts = [month + timedelta(days=7 * i) for i in range(parts)] + [end]
    return list(zip(cuts[:-1], cuts[1:]))


class _ChunkedSocrata(Source):
    """Downloads one CSV per time window; windows never cross a month boundary so the
    update logic can reuse every chunk older than the refetch tail."""

    columns: list[str] = []
    windows_per_month = 1
    page = 50000

    def variants_for(self, month: date) -> list[tuple[str, str]]:
        """(file prefix, dataset id) pairs to fetch for a month."""
        raise NotImplementedError

    def window_params(self, prefix: str, start: date, end: date) -> dict:
        raise NotImplementedError

    def extra_files(self, soc: Socrata, dest: Path) -> None:
        pass

    def fetch(self, dest: Path, previous: Path | None = None, force: bool = False) -> dict:
        dest.mkdir(parents=True, exist_ok=True)
        soc = Socrata(self.cfg)
        version = self.remote_version()
        cutoff = tail_cutoff(self.scfg.get("refetch_tail_months", 2))
        if previous is not None:
            # incremental update: chunks inside the refetch tail are always downloaded again
            for f in dest.glob("*.csv"):
                if (chunk_month(f.name) or date.min) >= cutoff:
                    f.unlink()
        reused = seed_from_previous(dest, previous, lambda n: (chunk_month(n) or cutoff) < cutoff)
        if reused:
            LOG.info("%s: reused %d chunks from previous snapshot (before %s)", self.name, reused, cutoff)
        self.extra_files(soc, dest)
        todo = []
        for m in month_starts(self.study_start, self.study_end):
            for prefix, ds in self.variants_for(m):
                for a, b in month_windows(m, self.windows_per_month):
                    f = dest / f"{prefix}_{a:%Y-%m-%d}.csv"
                    if force or not f.exists():
                        todo.append((prefix, ds, a, b, f))
        LOG.info("%s: %d chunks to download", self.name, len(todo))

        def work(item):
            prefix, ds, a, b, f = item
            rows = soc.query(ds, self.window_params(prefix, a, b), page=self.page)
            write_rows_csv(f, rows, self.columns)
            return f.name, len(rows)

        failed = []
        with ThreadPoolExecutor(max_workers=soc.parallel) as pool:
            futures = {pool.submit(work, t): t for t in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    name, n = fut.result()
                    LOG.info("%s: [%d/%d] %s (%d rows)", self.name, i, len(todo), name, n)
                except Exception as exc:  # noqa: BLE001 – keep going, report at the end
                    failed.append(futures[fut][4].name)
                    LOG.error("%s: chunk %s failed: %s", self.name, futures[fut][4].name, exc)
        if failed:
            raise RuntimeError(f"{self.name}: {len(failed)} chunks failed (re-run fetch to resume): {failed[:5]}")
        return self._manifest(dest, version, {"chunks_downloaded": len(todo), "chunks_reused": reused})


class TrafficSource(_ChunkedSocrata):
    """Chicago Traffic Tracker, historical congestion by region: raw 10-minute rows per month
    (about 130k rows/month).  Aggregation to hours happens in cleaning, where invalid speeds
    (<= 0 means "no estimate", extreme values) can be handled explicitly."""

    name = "traffic"
    columns = ["time", "region_id", "speed", "bus_count", "num_reads"]
    page = 100000

    def remote_version(self) -> str:
        return Socrata(self.cfg).rows_updated_at(self.scfg["dataset_id"])

    def variants_for(self, month):
        return [("region", self.scfg["dataset_id"])]

    def window_params(self, prefix, start, end):
        return {
            "$select": ",".join(self.columns),
            "$where": f"time >= '{start:%Y-%m-%d}T00:00:00' AND time < '{end:%Y-%m-%d}T00:00:00'",
            "$order": "time, region_id",
        }

    def extra_files(self, soc, dest):
        rows = soc.query(self.scfg["dataset_id"], {
            "$select": "region_id, region, description, west, east, south, north",
            "$group": "region_id, region, description, west, east, south, north",
            "$order": "region_id",
        })
        write_rows_csv(dest / "regions.csv", rows,
                       ["region_id", "region", "description", "west", "east", "south", "north"])


class TaxiSource(_ChunkedSocrata):
    """Taxi trips (2013-2023 and 2024-) -> trip counts per community area and 15-minute
    start time (the portal already rounds timestamps to 15 minutes).  Grouping on the raw
    timestamp is several times faster on the portal than date functions; ~weekly windows keep
    every query below the server time-out."""

    name = "taxi"
    columns = ["area", "ts", "trips"]
    windows_per_month = 4
    SWITCH = date(2024, 1, 1)  # first month served by the second dataset

    def remote_version(self) -> str:
        soc = Socrata(self.cfg)
        return max(soc.rows_updated_at(d) for d in self.scfg["dataset_ids"])

    def variants_for(self, month):
        old, new = self.scfg["dataset_ids"]
        ds = old if month < self.SWITCH else new
        sides = ["pickup"] + (["dropoff"] if self.scfg.get("include_dropoff", False) else [])
        return [(side, ds) for side in sides]

    def window_params(self, prefix, start, end):
        area = f"{prefix}_community_area"
        return {
            "$select": f"{area} AS area, trip_start_timestamp AS ts, count(*) AS trips",
            "$where": (f"trip_start_timestamp >= '{start:%Y-%m-%d}T00:00:00' "
                       f"AND trip_start_timestamp < '{end:%Y-%m-%d}T00:00:00'"),
            "$group": "area, ts",
            "$order": "area, ts",
        }


# --------------------------------------------------------------------------- 5 weather


class WeatherSource(Source):
    """Open-Meteo historical (ERA5) hourly weather at the 22 district centroids, in UTC."""

    name = "weather"
    depends_on = ("boundaries",)

    def last_available(self) -> date:
        return utcnow().date() - timedelta(days=self.scfg["archive_lag_days"])

    def remote_version(self) -> str:
        return self.last_available().isoformat()

    def fetch(self, dest: Path, previous: Path | None = None, force: bool = False) -> dict:
        import geopandas as gpd

        dest.mkdir(parents=True, exist_ok=True)
        districts = gpd.read_parquet(self.cfg.paths.clean / "districts.parquet").sort_values("district")
        last = min(self.last_available(), self.study_end)
        this_year = last.year
        seed_from_previous(dest, previous, lambda n: n.endswith(".json") and
                           re.search(r"(\d{4})", n) and int(re.search(r"(\d{4})", n).group(1)) < this_year)
        http = Http(retries=self.cfg["socrata"]["retries"], timeout=300)
        lat = ",".join(f"{v:.5f}" for v in districts["centroid_lat"])
        lon = ",".join(f"{v:.5f}" for v in districts["centroid_lon"])
        write_json(dest / "locations.json", {"district": districts["district"].tolist(),
                                             "lat": districts["centroid_lat"].round(5).tolist(),
                                             "lon": districts["centroid_lon"].round(5).tolist()})
        n = 0
        for year in range(self.study_start.year, this_year + 1):
            f = dest / f"weather_{year}.json"
            if f.exists() and not force and year < this_year:
                continue
            start = max(date(year, 1, 1), self.study_start)
            end = min(date(year, 12, 31), last)
            LOG.info("weather: downloading %s .. %s for %d districts", start, end, len(districts))
            r = http.get(self.scfg["api"], params={
                "latitude": lat, "longitude": lon, "start_date": start.isoformat(), "end_date": end.isoformat(),
                "hourly": ",".join(self.scfg["hourly"]), "timezone": "GMT",
            })
            payload = r.json()
            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(f"Open-Meteo error: {payload}")
            f.write_text(json.dumps(payload))
            n += 1
        return self._manifest(dest, self.remote_version(), {"years_downloaded": n, "last_date": last.isoformat()})


SOURCES: dict[str, type[Source]] = {
    s.name: s for s in (BoundariesSource, CrashesSource, RoadsSource, TrafficSource, TaxiSource, WeatherSource)
}
ORDER = ["boundaries", "crashes", "roads", "traffic", "taxi", "weather"]
