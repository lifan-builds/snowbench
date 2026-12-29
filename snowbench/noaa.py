"""Sample native NOAA ASNOW at nearest station grid points using public S3 byte ranges.

HRRR is cumulative since initialization. NBM is incremental (1h through f048,
6h on synoptic cycles 00/06/12/18Z out to f228+). Require the exact GRIB
accumulation range before differencing or summing. Missing values stay null and
are never imputed as zero.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import sys
import time
import urllib.error
from urllib.request import Request, urlopen

import numpy as np

from .common import CACHE, LEADS, USER_AGENT

NBM_BUCKET = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
HRRR_BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
METERS_PER_INCH = 0.0254


def _load_eccodes():
    import eccodes as ec

    return ec


def parse_idx_range(lines: list[str], day: str, cycle: str, start: int, end: int) -> tuple[int, int | None]:
    """Return exact (start_byte, end_byte_exclusive_or_None) for an ASNOW interval."""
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
    """Fetch a single ASNOW GRIB2 message via S3 .idx + HTTP 206 byte-range."""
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
    meta = {
        "url": url,
        "byte_range": [left, left + len(data) - 1],
        "published": published,
    }
    return data, meta


def message(model: str, init: datetime, hour: int, grid: str = "co") -> tuple[Path, dict]:
    """Fetch and cache a single hourly/cumulative NOAA ASNOW GRIB2 message."""
    day, cycle = init.strftime("%Y%m%d"), init.strftime("%H")
    if model == "hrrr":
        url = hrrr_url(init, hour)
        start = 0
    else:
        url = nbm_url(init, hour, grid=grid)
        start = hour - 1
    out_dir = CACHE / "noaa"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if model == "hrrr" or grid == "co" else f"-{grid}"
    path = out_dir / f"{model}{suffix}-{day}-{cycle}-{hour}.grib2"
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        data, meta = fetch_asnow_bytes(url, day, cycle, start, hour)
        path.write_bytes(data)
        meta_path.write_text(json.dumps(meta))
    return path, json.loads(meta_path.read_text())


def sample_grib_bytes(
    data: bytes,
    init: datetime,
    start_step: int,
    end_step: int,
    stations: list[dict],
    grids: dict[str, list[int]],
) -> np.ndarray:
    """Decode one GRIB2 message from bytes and sample nearest grid points."""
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


def sample(path: Path, init: datetime, hour: int, model: str, stations: list[dict], grids: dict[str, list[int]]) -> np.ndarray:
    start_step = 0 if model == "hrrr" else hour - 1
    return sample_grib_bytes(path.read_bytes(), init, start_step, hour, stations, grids)


def latest_synoptic_init(as_of: datetime, min_lag_hours: int = 2) -> datetime:
    """Floor (as_of - min_lag_hours) down to the latest synoptic 00/06/12/18Z cycle."""
    utc = as_of.astimezone(timezone.utc) - timedelta(hours=min_lag_hours)
    synoptic_hour = (utc.hour // 6) * 6
    return utc.replace(hour=synoptic_hour, minute=0, second=0, microsecond=0)


def nbm_lead_steps(
    init_time: datetime,
    issued_at: datetime,
    leads: tuple[int, ...] = LEADS,
) -> list[dict]:
    """Compute exact 6-hourly NBM ASNOW step lists for 24h and 48h windows at each lead.

    Past f048 NOAA NBM only publishes 6-hourly ASNOW accumulations ending at
    00/06/12/18Z, so every lead aligns cleanly to the targetDate 12:00Z boundary.
    """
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
            raise ValueError(
                f"Invalid offset {offset_s}s from {init_utc.isoformat()} to {window_start.isoformat()}"
            )
        offset_h = offset_s // 3600
        steps_24h = [offset_h + 6 * k for k in range(1, 5)]
        steps_48h = [offset_h + 6 * k for k in range(1, 9)]
        plans.append(
            {
                "lead_days": lead_days,
                "target_date": target_date,
                "window_start": window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "steps_24h": steps_24h,
                "steps_48h": steps_48h,
            }
        )
    return plans


def _probe_nbm_cycle(init_time: datetime, max_step: int, grids_needed: list[str]) -> bool:
    day, cycle = init_time.strftime("%Y%m%d"), init_time.strftime("%H")
    for grid in grids_needed:
        url = nbm_url(init_time, max_step, grid=grid)
        req = Request(url + ".idx", headers={"User-Agent": USER_AGENT})
        try:
            with _urlopen_with_retry(req, timeout=20, retries=2) as res:
                lines = res.read().decode("utf-8").splitlines()
            parse_idx_range(lines, day, cycle, max_step - 6, max_step)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return False
            raise
    return True


def _sum_meters(step_values: list[np.ndarray], idx: int) -> tuple[float | None, float | None]:
    vals = [float(arr[idx]) for arr in step_values]
    if any(not np.isfinite(v) or v < 0 for v in vals):
        return None, None
    total_m = sum(vals)
    return round(total_m / METERS_PER_INCH, 2), round(total_m * 100.0, 2)


def collect_nbm_ledger_rows(
    stations: list[dict],
    slugs_by_triplet: dict[str, list[str]],
    issued_at: datetime,
    leads: tuple[int, ...] = LEADS,
    max_workers: int = 8,
) -> list[dict]:
    """Collect native NOAA NBM ASNOW shadow ledger rows for all stations and leads."""
    if not stations:
        raise ValueError("stations list must not be empty")
    issued_utc = issued_at.astimezone(timezone.utc)
    by_grid: dict[str, list[dict]] = {}
    for st in stations:
        grid = "ak" if st.get("stateCode") == "AK" else "co"
        by_grid.setdefault(grid, []).append(st)

    candidate = latest_synoptic_init(issued_utc, min_lag_hours=2)
    init_time: datetime | None = None
    plans: list[dict] = []
    for step_back in (0, 6):
        probe_init = candidate - timedelta(hours=step_back)
        probe_plans = nbm_lead_steps(probe_init, issued_utc, leads=leads)
        max_step = max(p["steps_48h"][-1] for p in probe_plans)
        if _probe_nbm_cycle(probe_init, max_step, sorted(by_grid)):
            init_time = probe_init
            plans = probe_plans
            break
    if init_time is None:
        raise RuntimeError(
            f"No complete NOAA NBM synoptic cycle found at {candidate.isoformat()} or -6h"
        )

    day, cycle = init_time.strftime("%Y%m%d"), init_time.strftime("%H")
    unique_steps = sorted({step for plan in plans for step in plan["steps_48h"]})
    issued_iso = issued_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    init_iso = init_time.strftime("%Y-%m-%dT%H:%M:%SZ")

    rows: list[dict] = []
    for grid, grid_stations in sorted(by_grid.items()):
        def _fetch_one(end_step: int) -> tuple[int, bytes, dict]:
            url = nbm_url(init_time, end_step, grid=grid)
            data, meta = fetch_asnow_bytes(url, day, cycle, end_step - 6, end_step)
            return end_step, data, meta

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fetched = list(pool.map(_fetch_one, unique_steps))

        grid_cache: dict[str, list[int]] = {}
        sampled_by_step: dict[int, np.ndarray] = {}
        published_times: list[str] = []
        for end_step, data, meta in fetched:
            sampled_by_step[end_step] = sample_grib_bytes(
                data, init_time, end_step - 6, end_step, grid_stations, grid_cache
            )
            published_times.append(meta["published"])
        published_at = max(published_times)

        for st_idx, st in enumerate(grid_stations):
            triplet = st["stationTriplet"]
            slugs = sorted(slugs_by_triplet.get(triplet, []))
            for plan in plans:
                snow24_in, snow24_cm = _sum_meters(
                    [sampled_by_step[s] for s in plan["steps_24h"]], st_idx
                )
                snow48_in, snow48_cm = _sum_meters(
                    [sampled_by_step[s] for s in plan["steps_48h"]], st_idx
                )
                rows.append(
                    {
                        "type": "noaa_nbm",
                        "intervalVersion": 2,
                        "source": "noaa-nbm-s3",
                        "grid": grid,
                        "triplet": triplet,
                        "slugs": slugs,
                        "initTime": init_iso,
                        "issuedAt": issued_iso,
                        "publishedAt": published_at,
                        "targetDate": plan["target_date"],
                        "leadDays": plan["lead_days"],
                        "windowBoundary": "12:00Z",
                        "windowStart": plan["window_start"],
                        "stepHours": 6,
                        "snow24hIn": snow24_in,
                        "snow48hIn": snow48_in,
                        "snow24hCm": snow24_cm,
                        "snow48hCm": snow48_cm,
                    }
                )
    rows.sort(key=lambda r: (r["triplet"], r["leadDays"]))
    return rows


def fetch_synoptic_day(
    init_date: str,
    stations: list[dict],
    out_dir: Path,
    max_workers: int = 12,
    nbm_grids: dict[str, list[int]] | None = None,
    hrrr_grids: dict[str, list[int]] | None = None,
) -> dict:
    """Fetch one 18Z synoptic cycle of NOAA NBM (1d/3d/5d 24h + 1d 48h) and HRRR (1d 24h).

    Every target window starts at 12:00Z so 6-hourly NBM accumulations and cumulative
    HRRR differences align on identical boundaries and identical 18Z init time.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"synoptic-{init_date}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())

    init = datetime.fromisoformat(f"{init_date}T18:00:00+00:00")
    day, cycle = init.strftime("%Y%m%d"), "18"
    # End steps for 6h NBM intervals from 18Z:
    # lead 1d (18h -> D+1 12Z): 24h=[24,30,36,42], 48h=[24,30,36,42,48,54,60,66]
    # lead 3d (66h -> D+3 12Z): 24h=[72,78,84,90]
    # lead 5d (114h -> D+5 12Z): 24h=[120,126,132,138]
    nbm_steps = [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 120, 126, 132, 138]
    hrrr_steps = [18, 42]

    def _fetch(job: tuple[str, int]):
        model, step = job
        if model == "nbm":
            url = nbm_url(init, step, grid="co")
            data, meta = fetch_asnow_bytes(url, day, cycle, step - 6, step)
        else:
            url = hrrr_url(init, step)
            data, meta = fetch_asnow_bytes(url, day, cycle, 0, step)
        return model, step, data, meta

    jobs = [("nbm", s) for s in nbm_steps] + [("hrrr", s) for s in hrrr_steps]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fetched = list(pool.map(_fetch, jobs))

    if nbm_grids is None:
        nbm_grids = {}
    if hrrr_grids is None:
        hrrr_grids = {}

    nbm_vals: dict[int, np.ndarray] = {}
    hrrr_vals: dict[int, np.ndarray] = {}
    metas: dict[str, list[dict]] = {"nbm": [], "hrrr": []}
    for model, step, data, meta in fetched:
        if model == "nbm":
            nbm_vals[step] = sample_grib_bytes(data, init, step - 6, step, stations, nbm_grids)
            metas["nbm"].append({"step": step, **meta})
        else:
            hrrr_vals[step] = sample_grib_bytes(data, init, 0, step, stations, hrrr_grids)
            metas["hrrr"].append({"step": step, **meta})

    hrrr_diff = hrrr_vals[42] - hrrr_vals[18]
    plans = [
        {"lead_days": 1, "lead_hours": 18, "window_hours": 24, "steps": [24, 30, 36, 42], "has_hrrr": True},
        {"lead_days": 1, "lead_hours": 18, "window_hours": 48, "steps": [24, 30, 36, 42, 48, 54, 60, 66], "has_hrrr": False},
        {"lead_days": 3, "lead_hours": 66, "window_hours": 24, "steps": [72, 78, 84, 90], "has_hrrr": False},
        {"lead_days": 5, "lead_hours": 114, "window_hours": 24, "steps": [120, 126, 132, 138], "has_hrrr": False},
    ]
    targets = []
    for plan in plans:
        target_day = (init + timedelta(hours=plan["lead_hours"])).date().isoformat()
        window_start = f"{target_day}T12:00:00Z"
        nbm_map = {}
        hrrr_map = {}
        for idx, st in enumerate(stations):
            triplet = st["stationTriplet"]
            snow_in, _ = _sum_meters([nbm_vals[s] for s in plan["steps"]], idx)
            nbm_map[triplet] = snow_in
            if plan["has_hrrr"]:
                hv = float(hrrr_diff[idx])
                hrrr_map[triplet] = round(hv / METERS_PER_INCH, 3) if np.isfinite(hv) and hv >= 0 else None
        targets.append(
            {
                "target_date": target_day,
                "window_start": window_start,
                "window_hours": plan["window_hours"],
                "lead_days": plan["lead_days"],
                "lead_hours": plan["lead_hours"],
                "nbm_in": nbm_map,
                "hrrr_in": hrrr_map if plan["has_hrrr"] else None,
            }
        )

    product = {
        "schema_version": "snowbench-noaa-synoptic-0.2",
        "init_time": init.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license": {
            "source": "NOAA/NCEP public-domain operational model data (AWS S3)",
            "attribution": "NOAA/NCEP",
        },
        "messages": metas,
        "targets": targets,
    }
    out_path.write_text(json.dumps(product, allow_nan=False))
    return product


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", nargs="?", help="First target UTC date (YYYY-MM-DD) for backtest mode")
    parser.add_argument("last", nargs="?", help="Last target UTC date (YYYY-MM-DD) for backtest mode")
    parser.add_argument("--model", choices=["hrrr", "nbm"], help="NOAA model for backtest mode")
    parser.add_argument("--synoptic", action="store_true", help="Fetch 18Z synoptic NBM (1d/3d/5d, 24h+48h) + HRRR (1d 24h) for init dates FIRST..LAST")
    parser.add_argument("--out-dir", type=Path, default=CACHE / "noaa_v2", help="Output directory for --synoptic mode")
    parser.add_argument("--ledger", action="store_true", help="Collect live NOAA NBM ledger rows from stdin JSON")
    parser.add_argument("--issued-at", help="ISO UTC timestamp for --ledger mode")
    args = parser.parse_args()

    if args.ledger:
        payload = json.load(sys.stdin)
        issued_raw = args.issued_at or payload.get("issuedAt")
        issued_at = (
            datetime.fromisoformat(issued_raw.replace("Z", "+00:00"))
            if issued_raw
            else datetime.now(timezone.utc)
        )
        rows = collect_nbm_ledger_rows(
            payload["stations"],
            payload.get("slugsByTriplet", {}),
            issued_at,
        )
        print(json.dumps(rows, allow_nan=False))
        return

    if args.synoptic:
        if not args.first or not args.last:
            parser.error("--synoptic requires FIRST LAST init dates (YYYY-MM-DD)")
        stations = [
            s
            for s in json.loads((CACHE / "awdb/stations.json").read_text())
            if s["stateCode"] != "AK" and s["operator"] == "NRCS"
        ]
        nbm_grids: dict[str, list[int]] = {}
        hrrr_grids: dict[str, list[int]] = {}
        cur = datetime.fromisoformat(args.first + "T00:00:00+00:00")
        end = datetime.fromisoformat(args.last + "T00:00:00+00:00")
        while cur <= end:
            d_str = cur.date().isoformat()
            prod = fetch_synoptic_day(d_str, stations, args.out_dir, nbm_grids=nbm_grids, hrrr_grids=hrrr_grids)
            t0 = prod["targets"][0]
            nbm_max = max((v for v in t0["nbm_in"].values() if v is not None), default=0.0)
            hrrr_max = max((v for v in (t0["hrrr_in"] or {}).values() if v is not None), default=0.0)
            print(f"synoptic {d_str} -> {t0['target_date']} nbm_max={nbm_max:.2f}in hrrr_max={hrrr_max:.2f}in", flush=True)
            cur += timedelta(days=1)
        return

    if not args.first or not args.last or not args.model:
        parser.error("Backtest mode requires FIRST LAST --model {hrrr,nbm} (or pass --ledger/--synoptic)")

    model = args.model
    stations = [
        s
        for s in json.loads((CACHE / "awdb/stations.json").read_text())
        if s["stateCode"] != "AK" and s["operator"] == "NRCS"
    ]
    out = CACHE / "noaa"
    out.mkdir(parents=True, exist_ok=True)
    grids: dict[str, list[int]] = {}
    target = datetime.fromisoformat(args.first + "T13:00:00+00:00")
    with ThreadPoolExecutor(4) as pool:
        while target.date().isoformat() <= args.last:
            init = target - timedelta(hours=19)
            hours = [19, 43] if model == "hrrr" else list(range(20, 44))
            msgs = list(pool.map(lambda h: message(model, init, h), hours))
            values = [sample(path, init, h, model, stations, grids) for (path, _), h in zip(msgs, hours)]
            totals = values[1] - values[0] if model == "hrrr" else np.sum(values, axis=0)
            product = {
                "init_time": init.isoformat(),
                "model": model,
                "window_start": target.isoformat(),
                "window_hours": 24,
                "messages": [meta for _, meta in msgs],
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
            (out / f"{model}-{target.date()}.json").write_text(json.dumps(product, allow_nan=False))
            print(model, target.date(), np.nanmax(totals), flush=True)
            target += timedelta(days=1)


if __name__ == "__main__":
    main()
