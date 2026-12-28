"""Sample native NOAA/NCEP operational ASNOW GRIB2 messages via public S3 byte ranges.

Data source: NOAA Open Data Dissemination (NODD), US Public Domain (17 U.S.C. 105).
HRRR is cumulative since initialization; NBM is incremental (1h through f048,
6h on synoptic cycles 00/06/12/18Z out to f228+). Missing values stay null and
are never imputed as zero.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import time
import urllib.error
from urllib.request import Request, urlopen

import numpy as np

from snowbench.common import CACHE, DATA, LEADS, USER_AGENT

NBM_BUCKET = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
HRRR_BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
METERS_PER_INCH = 0.0254


def _load_eccodes():
    import eccodes as ec

    return ec


def parse_idx_range(lines: list[str], day: str, cycle: str, start: int, end: int) -> tuple[int, int | None]:
    suffix = f":d={day}{cycle}:ASNOW:surface:{start}-{end} hour acc fcst:"
    matches = [idx for idx, line in enumerate(lines) if line.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 idx match for {suffix}, found {len(matches)}")
    idx = matches[0]
    left = int(lines[idx].split(":")[1])
    right = int(lines[idx + 1].split(":")[1]) if idx + 1 < len(lines) else None
    if right is not None and right <= left:
        raise ValueError(f"Invalid byte range [{left}, {right}) for {suffix}")
    return left, right


def _urlopen_with_retry(req: Request | str, timeout: int, retries: int = 3):
    for attempt in range(retries):
        try:
            return urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as err:
            if err.code in (408, 429) or err.code >= 500:
                if attempt + 1 < retries:
                    time.sleep(2 ** attempt)
                    continue
            raise
        except urllib.error.URLError:
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("Retries exhausted")


def nbm_url(init: datetime, hour: int, grid: str = "co") -> str:
    day, cycle = init.strftime("%Y%m%d"), init.strftime("%H")
    return f"{NBM_BUCKET}/blend.{day}/{cycle}/core/blend.t{cycle}z.core.f{hour:03d}.{grid}.grib2"


def hrrr_url(init: datetime, hour: int) -> str:
    day, cycle = init.strftime("%Y%m%d"), init.strftime("%H")
    return f"{HRRR_BUCKET}/hrrr.{day}/conus/hrrr.t{cycle}z.wrfsfcf{hour:02d}.grib2"


def fetch_asnow_bytes(url: str, day: str, cycle: str, start: int, end: int, timeout: int = 60) -> tuple[bytes, dict]:
    idx_req = Request(url + ".idx", headers={"User-Agent": USER_AGENT})
    with _urlopen_with_retry(idx_req, timeout=45) as response:
        lines = response.read().decode("utf-8").splitlines()
    left, right = parse_idx_range(lines, day, cycle, start, end)
    byte_range = f"bytes={left}-{right - 1}" if right is not None else f"bytes={left}-"
    msg_req = Request(url, headers={"Range": byte_range, "User-Agent": USER_AGENT})
    with _urlopen_with_retry(msg_req, timeout=timeout) as res:
        data = res.read()
        if res.status != 206:
            raise ValueError(f"Expected HTTP 206 for {url}, got {res.status}")
        if right is not None and len(data) != right - left:
            raise ValueError(f"Truncated byte range for {url}: expected {right - left}, got {len(data)}")
        published = parsedate_to_datetime(res.headers["Last-Modified"]).astimezone(timezone.utc).isoformat()
    meta = {"url": url, "byte_range": [left, left + len(data) - 1], "published": published}
    return data, meta


def sample_grib_bytes(
    data: bytes,
    init: datetime,
    start_step: int,
    end_step: int,
    stations: list[dict],
    grids: dict[str, list[int]],
) -> np.ndarray:
    ec = _load_eccodes()
    gid = ec.codes_new_from_message(data)
    try:
        info = [ec.codes_get(gid, k) for k in ("dataDate", "dataTime", "startStep", "endStep")]
        expected = [int(init.strftime("%Y%m%d")), init.hour * 100, start_step, end_step]
        if info != expected:
            raise ValueError(f"GRIB metadata mismatch: expected {expected}, got {info}")
        grid_md5 = ec.codes_get(gid, "md5GridSection")
        if grid_md5 not in grids:
            lat = ec.codes_get_array(gid, "latitudes")
            lon = ec.codes_get_array(gid, "longitudes")
            indices = []
            for s in stations:
                d = (lat - s["latitude"]) ** 2 + (
                    ((lon % 360) - (s["longitude"] % 360)) * np.cos(np.radians(s["latitude"]))
                ) ** 2
                indices.append(int(np.argmin(d)))
            grids[grid_md5] = indices
        values = np.array(ec.codes_get_elements(gid, "values", grids[grid_md5]), dtype=float)
        values[values == ec.codes_get(gid, "missingValue")] = np.nan
        return values
    finally:
        ec.codes_release(gid)


def latest_synoptic_init(as_of: datetime, min_lag_hours: int = 2) -> datetime:
    utc = as_of.astimezone(timezone.utc) - timedelta(hours=min_lag_hours)
    return utc.replace(hour=(utc.hour // 6) * 6, minute=0, second=0, microsecond=0)


def nbm_lead_steps(init_time: datetime, issued_at: datetime, leads: tuple[int, ...] = LEADS) -> list[dict]:
    init_utc = init_time.astimezone(timezone.utc)
    issued_utc = issued_at.astimezone(timezone.utc)
    if init_utc.hour % 6 != 0 or init_utc.minute != 0 or init_utc.second != 0:
        raise ValueError(f"NBM synoptic init must be on 00/06/12/18Z, got {init_utc.isoformat()}")
    plans = []
    for lead_days in leads:
        target_date = (issued_utc + timedelta(days=lead_days)).date().isoformat()
        window_start = datetime.fromisoformat(f"{target_date}T12:00:00+00:00")
        offset_s = int((window_start - init_utc).total_seconds())
        if offset_s <= 0 or offset_s % (6 * 3600) != 0:
            raise ValueError(f"Invalid offset {offset_s}s from {init_utc.isoformat()} to {window_start.isoformat()}")
        offset_h = offset_s // 3600
        plans.append(
            {
                "lead_days": lead_days,
                "target_date": target_date,
                "window_start": window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "steps_24h": [offset_h + 6 * k for k in range(1, 5)],
                "steps_48h": [offset_h + 6 * k for k in range(1, 9)],
            }
        )
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="First target UTC date (YYYY-MM-DD)")
    parser.add_argument("last", help="Last target UTC date (YYYY-MM-DD)")
    parser.add_argument("--model", choices=("hrrr", "nbm"), required=True)
    parser.add_argument("--stations", type=Path, default=DATA / "stations.json")
    parser.add_argument("--out-dir", type=Path, default=CACHE / "noaa")
    args = parser.parse_args()

    stations = [s for s in json.loads(args.stations.read_text()) if s.get("stateCode") != "AK"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grids: dict[str, list[int]] = {}
    target = datetime.fromisoformat(args.first + "T13:00:00+00:00")
    with ThreadPoolExecutor(4) as pool:
        while target.date().isoformat() <= args.last:
            init = target - timedelta(hours=19)
            day, cycle = init.strftime("%Y%m%d"), init.strftime("%H")
            hours = [19, 43] if args.model == "hrrr" else list(range(20, 44))

            def _fetch(h: int) -> tuple[int, bytes, dict]:
                url = hrrr_url(init, h) if args.model == "hrrr" else nbm_url(init, h)
                start = 0 if args.model == "hrrr" else h - 1
                data, meta = fetch_asnow_bytes(url, day, cycle, start, h)
                return h, data, meta

            fetched = list(pool.map(_fetch, hours))
            values = [
                sample_grib_bytes(data, init, 0 if args.model == "hrrr" else h - 1, h, stations, grids)
                for h, data, _ in fetched
            ]
            totals = values[1] - values[0] if args.model == "hrrr" else np.sum(values, axis=0)
            product = {
                "init_time": init.isoformat(),
                "model": args.model,
                "window_start": target.isoformat(),
                "window_hours": 24,
                "messages": [meta for _, _, meta in fetched],
                "license": {
                    "source": "NOAA/NCEP public-domain operational model data",
                    "attribution": "NOAA/NCEP",
                },
                "snow_in": {
                    s["stationTriplet"]: round(float(v) / METERS_PER_INCH, 5)
                    if np.isfinite(v) and v >= 0
                    else None
                    for v, s in zip(totals, stations)
                },
            }
            (args.out_dir / f"{args.model}-{target.date()}.json").write_text(
                json.dumps(product, allow_nan=False)
            )
            print(args.model, target.date(), np.nanmax(totals), flush=True)
            target += timedelta(days=1)


if __name__ == "__main__":
    main()
