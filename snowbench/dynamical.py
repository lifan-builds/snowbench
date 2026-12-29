"""Zero-quota Dynamical.org Zarr v3 collector for NOAA GEFS 31-member ensemble & HRRR.

Reads public-domain NOAA/NCEP archives hosted on https://data.dynamical.org using
HTTP byte-range requests against Zarr v3 ``sharding_indexed`` shards and a minimal
Blosc1-zstd decoder (numpy + zstandard, zero extra runtime packages).

Every forecast window is aligned to SnowBench's 12:00Z synoptic boundary and keeps
strict causality (init_time < window_start). Missing values remain null and are
never imputed as zero.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import struct
import time
import urllib.request
from typing import Any

import aiohttp
import numpy as np
import zstandard

from .common import CACHE, LEADS, SEGMENTS, USER_AGENT

GEFS_BASE = "https://data.dynamical.org/noaa/gefs/forecast-35-day/latest.zarr"
HRRR_BASE = "https://data.dynamical.org/noaa/hrrr/forecast-48-hour/latest.zarr"
WINDOWS = (24, 48, 72)
METERS_PER_INCH = 0.0254
MM_PER_INCH = 25.4


def decode_blosc(buf: bytes) -> bytes:
    """Decode a Blosc1 frame compressed with Zstd (with optional byte shuffle)."""
    if len(buf) < 16:
        raise ValueError(f"Truncated Blosc1 header: {len(buf)} bytes")
    _ver, _verlz, flags, typesize, nbytes, blocksize, _cbytes = struct.unpack(
        "<BBBBIII", buf[:16]
    )
    if flags & 0x02:  # BLOSC_MEMCPYED
        return buf[16 : 16 + nbytes]
    byte_shuffle = bool(flags & 0x01)
    bit_shuffle = bool(flags & 0x04)
    if bit_shuffle:
        raise NotImplementedError("Blosc1 bitshuffle is not supported")
    nblocks = math.ceil(nbytes / blocksize)
    offsets = struct.unpack(f"<{nblocks}I", buf[16 : 16 + 4 * nblocks])
    dctx = zstandard.ZstdDecompressor()
    out = bytearray()
    for i, off in enumerate(offsets):
        bsize = blocksize if i < nblocks - 1 else (nbytes - blocksize * (nblocks - 1))
        csize = struct.unpack("<i", buf[off : off + 4])[0]
        if csize < 0:
            raise ValueError(f"Invalid Blosc1 block compressed size: {csize}")
        comp = buf[off + 4 : off + 4 + csize]
        if csize == bsize and (len(comp) < 4 or comp[:4] != b"\x28\xb5\x2f\xfd"):
            block = comp
        else:
            block = dctx.decompress(comp, max_output_size=bsize)
        if byte_shuffle and typesize > 1:
            n_el = len(block) // typesize
            rem = len(block) % typesize
            out.extend(
                np.frombuffer(block[: n_el * typesize], dtype=np.uint8)
                .reshape(typesize, n_el)
                .T.tobytes()
            )
            if rem:
                out.extend(block[n_el * typesize :])
        else:
            out.extend(block)
    return bytes(out)


def parse_shard_index(index_bytes: bytes, inner_per_shard: tuple[int, ...]) -> np.ndarray:
    """Parse trailing Zarr v3 sharding_indexed table (uint64 offset/nbytes + crc32c)."""
    expected = math.prod(inner_per_shard) * 16 + 4
    if len(index_bytes) != expected:
        raise ValueError(f"Expected {expected} shard index bytes, got {len(index_bytes)}")
    return np.frombuffer(index_bytes[:-4], dtype="<u8").reshape(*inner_per_shard, 2)


def compute_gefs_member_snow_in(
    precip_rate_mm_s: np.ndarray,
    cat_snow: np.ndarray,
    temp_c: np.ndarray,
    dt_seconds: np.ndarray,
) -> np.ndarray:
    """Convert GEFS 31-member (members, steps) precipitation + temp + cat_snow to snowfall inches.

    Uses deterministic temperature-dependent SLR (12 - 0.65*T_c, clipped to [5, 22])
    gated by categorical_snow_surface. Any member with non-finite steps stays NaN.
    """
    valid_p = np.isfinite(precip_rate_mm_s) & (precip_rate_mm_s >= 0.0)
    valid_t = np.isfinite(temp_c)
    if not (valid_p.all() and valid_t.all()):
        # Mask individual members that have any missing step in the window
        member_ok = valid_p.all(axis=1) & valid_t.all(axis=1)
    else:
        member_ok = np.ones(precip_rate_mm_s.shape[0], dtype=bool)

    precip_mm = np.where(valid_p, np.maximum(0.0, precip_rate_mm_s) * dt_seconds[None, :], 0.0)
    snow_flag = np.where(
        np.isfinite(cat_snow),
        np.clip(cat_snow, 0.0, 1.0),
        np.where(temp_c <= 0.5, 1.0, 0.0),
    )
    slr = np.clip(12.0 - 0.65 * temp_c, 5.0, 22.0)
    slr = np.where(temp_c > 2.5, 0.0, slr)
    step_snow_in = (precip_mm * snow_flag * slr) / MM_PER_INCH
    totals = step_snow_in.sum(axis=1)
    totals = np.where(member_ok, totals, np.nan)
    return totals


def summarize_ensemble(
    member_snow_in: np.ndarray,
    member_qpf_in: np.ndarray,
    member_temp_c: np.ndarray,
) -> dict[str, float | None]:
    """Summarize 31-member GEFS window distribution into deterministic features."""
    snow = member_snow_in[np.isfinite(member_snow_in)]
    qpf = member_qpf_in[np.isfinite(member_qpf_in)]
    temp = member_temp_c[np.isfinite(member_temp_c)]
    if len(snow) < 15:
        return {
            "mean_in": None,
            "p10_in": None,
            "p50_in": None,
            "p90_in": None,
            "std_in": None,
            "iqr_in": None,
            "prob_ge3": None,
            "prob_ge6": None,
            "qpf_in": None,
            "temp_c": None,
        }
    q10, q25, q50, q75, q90 = np.percentile(snow, [10, 25, 50, 75, 90])
    return {
        "mean_in": round(float(np.mean(snow)), 3),
        "p10_in": round(float(q10), 3),
        "p50_in": round(float(q50), 3),
        "p90_in": round(float(q90), 3),
        "std_in": round(float(np.std(snow)), 3),
        "iqr_in": round(float(q75 - q25), 3),
        "prob_ge3": round(float(np.mean(snow >= 3.0)), 4),
        "prob_ge6": round(float(np.mean(snow >= 6.0)), 4),
        "qpf_in": round(float(np.mean(qpf)), 3) if len(qpf) >= 15 else None,
        "temp_c": round(float(np.mean(temp)), 2) if len(temp) >= 15 else None,
    }


def _http_get_sync(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _read_1d_sync(base: str, cm: dict, name: str) -> np.ndarray:
    m = cm[name]
    raw = _http_get_sync(f"{base}/{name}/c/0")
    codecs = [c["name"] for c in m["codecs"]]
    if "blosc" in codecs:
        raw = decode_blosc(raw)
    elif "zstd" in codecs:
        raw = zstandard.ZstdDecompressor().decompress(raw)
    dt = np.dtype(m["data_type"]).newbyteorder("<")
    return np.frombuffer(raw, dtype=dt)[: m["shape"][0]].copy()


async def _fetch_range(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    url: str,
    range_hdr: str,
    retries: int = 4,
) -> bytes | None:
    headers = {"User-Agent": USER_AGENT, "Range": range_hdr}
    for attempt in range(retries):
        async with sem:
            try:
                async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=45)) as resp:
                    if resp.status == 404:
                        return None
                    if resp.status in (200, 206):
                        return await resp.read()
                    if resp.status in (429, 500, 502, 503, 504):
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    raise RuntimeError(f"HTTP {resp.status} for {url}")
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt + 1 < retries:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise
    raise RuntimeError(f"Exhausted retries for {url}")


def _build_gefs_step_plans(lead_hours: np.ndarray, leads: tuple[int, ...] = LEADS) -> list[dict[str, Any]]:
    """Precompute exact lead_time array index slices for each (lead_days, window_hours)."""
    # lead_hours[k] is the end of step k (avg since lead_hours[k-1]).
    plans = []
    for lead_days in leads:
        start_h = lead_days * 24 + 12  # D 00Z -> (D + lead_days) 12Z
        for win_h in WINDOWS:
            end_h = start_h + win_h
            # Include steps with start_h < lead_hours <= end_h
            idxs = [int(i) for i in range(1, len(lead_hours)) if start_h < lead_hours[i] <= end_h]
            if not idxs:
                continue
            dt_s = np.array([(lead_hours[i] - lead_hours[i - 1]) * 3600.0 for i in idxs], dtype=np.float64)
            # Verify exact total duration matches window_hours
            if abs(dt_s.sum() - win_h * 3600.0) > 1.0:
                continue
            plans.append(
                {
                    "lead_days": lead_days,
                    "window_hours": win_h,
                    "idxs": idxs,
                    "dt_s": dt_s,
                }
            )
    return plans


async def fetch_gefs_dates(
    stations: list[dict],
    init_dates: list[str],
    out_dir: Path,
    concurrency: int = 48,
    max_lead_days: int = 7,
) -> dict[str, int]:
    """Fetch 31-member GEFS ensemble snow/QPF/temp features from Dynamical.org Zarr v3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo_dates = [d for d in init_dates if not (out_dir / f"gefs-{d}.json").exists()]
    if not todo_dates:
        return {"fetched": 0, "skipped": len(init_dates)}

    meta = json.loads(_http_get_sync(f"{GEFS_BASE}/zarr.json"))["consolidated_metadata"]["metadata"]
    init_time = _read_1d_sync(GEFS_BASE, meta, "init_time")
    lead_time = _read_1d_sync(GEFS_BASE, meta, "lead_time")
    lat = _read_1d_sync(GEFS_BASE, meta, "latitude")
    lon = _read_1d_sync(GEFS_BASE, meta, "longitude")
    lead_hours = lead_time / 3600.0

    init_to_idx = {
        datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d"): i
        for i, ts in enumerate(init_time)
    }

    leads_used = tuple(l for l in LEADS if l <= max_lead_days)
    plans = _build_gefs_step_plans(lead_hours, leads_used)
    max_lead_idx = max(max(p["idxs"]) for p in plans)

    pm = meta["precipitation_surface"]
    outer = tuple(pm["chunk_grid"]["configuration"]["chunk_shape"])
    inner = tuple(pm["codecs"][0]["configuration"]["chunk_shape"])
    ips = tuple(math.ceil(o / i) for o, i in zip(outer, inner))
    index_bytes = math.prod(ips) * 16 + 4
    needed_lead_chunks = sorted({idx // inner[2] for p in plans for idx in p["idxs"]})

    # Map stations to (shard_lat, shard_lon, in_lat, in_lon)
    chunk_groups: dict[tuple[int, int, int, int], list[tuple[str, int, int]]] = {}
    for s in stations:
        li = int(np.argmin(np.abs(lat - s["latitude"])))
        lo = int(np.argmin(np.abs(lon - s["longitude"])))
        key = (li // outer[3], lo // outer[4], (li % outer[3]) // inner[3], (lo % outer[4]) // inner[4])
        chunk_groups.setdefault(key, []).append(
            (s["stationTriplet"], (li % outer[3]) % inner[3], (lo % outer[4]) % inner[4])
        )
    shard_spatial = sorted({(k[0], k[1]) for k in chunk_groups})
    vars_needed = ("precipitation_surface", "categorical_snow_surface", "temperature_2m")

    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)
    fetched = 0
    missing_days = 0

    async with aiohttp.ClientSession(connector=connector) as session:
        async def _fetch_var_day(var: str, init_idx: int) -> dict[str, np.ndarray] | None:
            station_series: dict[str, np.ndarray] = {
                s["stationTriplet"]: np.full((31, max_lead_idx + 1), np.nan, dtype=np.float32)
                for s in stations
            }
            for slat, slon in shard_spatial:
                shard_url = f"{GEFS_BASE}/{var}/c/{init_idx}/0/0/{slat}/{slon}"
                idx_buf = await _fetch_range(session, sem, shard_url, f"bytes=-{index_bytes}")
                if idx_buf is None:
                    return None
                idx_arr = parse_shard_index(idx_buf, ips)

                async def _one_inner(lc: int, il: int, io: int) -> None:
                    off = int(idx_arr[0, 0, lc, il, io, 0])
                    nb = int(idx_arr[0, 0, lc, il, io, 1])
                    if off == 0xFFFFFFFFFFFFFFFF or nb == 0:
                        return
                    raw = await _fetch_range(session, sem, shard_url, f"bytes={off}-{off + nb - 1}")
                    if raw is None:
                        return
                    arr = np.frombuffer(decode_blosc(raw), dtype="<f4").reshape(*inner)
                    l0 = lc * inner[2]
                    l1 = min(l0 + inner[2], max_lead_idx + 1)
                    take = l1 - l0
                    if take <= 0:
                        return
                    for triplet, rl, ro in chunk_groups[(slat, slon, il, io)]:
                        station_series[triplet][:, l0:l1] = arr[0, :, :take, rl, ro]

                inner_tasks = [
                    _one_inner(lc, k[2], k[3])
                    for lc in needed_lead_chunks
                    for k in chunk_groups
                    if k[0] == slat and k[1] == slon
                ]
                await asyncio.gather(*inner_tasks)
            return station_series

        async def _process_day(d_str: str) -> bool:
            init_idx = init_to_idx.get(d_str)
            if init_idx is None:
                return False
            results = await asyncio.gather(*(_fetch_var_day(v, init_idx) for v in vars_needed))
            if any(r is None for r in results):
                return False
            precip_map, snow_map, temp_map = results
            init_dt = datetime.fromisoformat(f"{d_str}T00:00:00+00:00")
            targets = []
            for plan in plans:
                target_day = (init_dt + timedelta(days=plan["lead_days"])).date().isoformat()
                idxs = plan["idxs"]
                dt_s = plan["dt_s"]
                st_out = {}
                for s in stations:
                    triplet = s["stationTriplet"]
                    p = precip_map[triplet][:, idxs]
                    cs = snow_map[triplet][:, idxs]
                    tc = temp_map[triplet][:, idxs]
                    member_snow = compute_gefs_member_snow_in(p, cs, tc, dt_s)
                    member_qpf = np.where(
                        np.isfinite(p).all(axis=1),
                        (np.maximum(0.0, p) * dt_s[None, :]).sum(axis=1) / MM_PER_INCH,
                        np.nan,
                    )
                    member_temp = np.where(np.isfinite(tc).all(axis=1), tc.mean(axis=1), np.nan)
                    st_out[triplet] = summarize_ensemble(member_snow, member_qpf, member_temp)
                targets.append(
                    {
                        "target_date": target_day,
                        "window_start": f"{target_day}T12:00:00Z",
                        "window_hours": plan["window_hours"],
                        "lead_days": plan["lead_days"],
                        "stations": st_out,
                    }
                )
            payload = {
                "schema_version": "snowbench-dynamical-gefs-0.1",
                "dataset_id": "noaa-gefs-forecast-35-day",
                "init_time": f"{d_str}T00:00:00Z",
                "members": 31,
                "license": "US Public Domain (NOAA/NCEP GEFS processed by dynamical.org)",
                "targets": targets,
            }
            (out_dir / f"gefs-{d_str}.json").write_text(json.dumps(payload, separators=(",", ":")))
            return True

        # Process in batches of 8 days so memory stays tiny and progress prints cleanly
        batch_size = 8
        t0 = time.time()
        for start in range(0, len(todo_dates), batch_size):
            batch = todo_dates[start : start + batch_size]
            oks = await asyncio.gather(*(_process_day(d) for d in batch))
            fetched += sum(1 for ok in oks if ok)
            missing_days += sum(1 for ok in oks if not ok)
            done = start + len(batch)
            if done % 32 == 0 or done == len(todo_dates):
                elapsed = time.time() - t0
                print(
                    f"gefs {done}/{len(todo_dates)} fetched={fetched} missing={missing_days} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    return {"fetched": fetched, "missing": missing_days, "skipped": len(init_dates) - len(todo_dates)}


async def fetch_hrrr_dates(
    stations: list[dict],
    init_dates: list[str],
    out_dir: Path,
    concurrency: int = 36,
) -> dict[str, int]:
    """Fetch 18Z HRRR native snowfall_surface (1d 24h 12:00Z window) from Dynamical.org Zarr v3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo_dates = [d for d in init_dates if not (out_dir / f"hrrr-{d}.json").exists()]
    if not todo_dates:
        return {"fetched": 0, "skipped": len(init_dates)}

    conus = [s for s in stations if s.get("stateCode") != "AK"]
    meta = json.loads(_http_get_sync(f"{HRRR_BASE}/zarr.json"))["consolidated_metadata"]["metadata"]
    init_time = _read_1d_sync(HRRR_BASE, meta, "init_time")
    hlat = np.frombuffer(decode_blosc(_http_get_sync(f"{HRRR_BASE}/latitude/c/0/0")), dtype="<f4").reshape(1059, 1799)
    hlon = np.frombuffer(decode_blosc(_http_get_sync(f"{HRRR_BASE}/longitude/c/0/0")), dtype="<f4").reshape(1059, 1799)

    init_18z_to_idx = {}
    for i, ts in enumerate(init_time):
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        if dt.hour == 18:
            init_18z_to_idx[dt.strftime("%Y-%m-%d")] = i

    sm = meta["snowfall_surface"]
    outer = tuple(sm["chunk_grid"]["configuration"]["chunk_shape"])
    inner = tuple(sm["codecs"][0]["configuration"]["chunk_shape"])
    ips = tuple(math.ceil(o / i) for o, i in zip(outer, inner))
    index_bytes = math.prod(ips) * 16 + 4

    chunk_groups: dict[tuple[int, int], list[tuple[str, int, int]]] = {}
    for s in conus:
        d2 = (hlat - s["latitude"]) ** 2 + ((hlon - s["longitude"]) * math.cos(math.radians(s["latitude"]))) ** 2
        yi, xi = np.unravel_index(int(np.argmin(d2)), hlat.shape)
        key = (int(yi // inner[2]), int(xi // inner[3]))
        chunk_groups.setdefault(key, []).append(
            (s["stationTriplet"], int(yi % inner[2]), int(xi % inner[3]))
        )

    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)
    fetched = 0
    missing_days = 0

    async with aiohttp.ClientSession(connector=connector) as session:
        async def _process_day(d_str: str) -> bool:
            init_idx = init_18z_to_idx.get(d_str)
            if init_idx is None:
                return False
            shard_url = f"{HRRR_BASE}/snowfall_surface/c/{init_idx}/0/0/0"
            idx_buf = await _fetch_range(session, sem, shard_url, f"bytes=-{index_bytes}")
            if idx_buf is None:
                return False
            idx_arr = parse_shard_index(idx_buf, ips)
            snow_by_station: dict[str, float | None] = {}

            async def _one_chunk(iy: int, ix: int) -> None:
                off = int(idx_arr[0, 0, iy, ix, 0])
                nb = int(idx_arr[0, 0, iy, ix, 1])
                if off == 0xFFFFFFFFFFFFFFFF or nb == 0:
                    return
                raw = await _fetch_range(session, sem, shard_url, f"bytes={off}-{off + nb - 1}")
                if raw is None:
                    return
                arr = np.frombuffer(decode_blosc(raw), dtype="<f4").reshape(*inner)
                # 18Z init -> steps 19..42 cover D+1 12:00Z .. D+2 12:00Z (24 hourly rates in m/s)
                for triplet, ry, rx in chunk_groups[(iy, ix)]:
                    vals = arr[0, 19:43, ry, rx]
                    if vals.shape[0] == 24 and np.isfinite(vals).all():
                        total_in = float(np.maximum(0.0, vals).sum() * 3600.0 / METERS_PER_INCH)
                        snow_by_station[triplet] = round(total_in, 3)
                    else:
                        snow_by_station[triplet] = None

            await asyncio.gather(*(_one_chunk(iy, ix) for iy, ix in chunk_groups))
            target_day = (datetime.fromisoformat(f"{d_str}T18:00:00+00:00") + timedelta(hours=18)).date().isoformat()
            payload = {
                "schema_version": "snowbench-dynamical-hrrr-0.1",
                "dataset_id": "noaa-hrrr-forecast-48-hour",
                "init_time": f"{d_str}T18:00:00Z",
                "target_date": target_day,
                "window_start": f"{target_day}T12:00:00Z",
                "window_hours": 24,
                "lead_days": 1,
                "license": "US Public Domain (NOAA/NCEP HRRR processed by dynamical.org)",
                "hrrr_in": snow_by_station,
            }
            (out_dir / f"hrrr-{d_str}.json").write_text(json.dumps(payload, separators=(",", ":")))
            return True

        batch_size = 10
        t0 = time.time()
        for start in range(0, len(todo_dates), batch_size):
            batch = todo_dates[start : start + batch_size]
            oks = await asyncio.gather(*(_process_day(d) for d in batch))
            fetched += sum(1 for ok in oks if ok)
            missing_days += sum(1 for ok in oks if not ok)
            done = start + len(batch)
            if done % 40 == 0 or done == len(todo_dates):
                print(
                    f"hrrr {done}/{len(todo_dates)} fetched={fetched} missing={missing_days} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    return {"fetched": fetched, "missing": missing_days, "skipped": len(init_dates) - len(todo_dates)}


def segment_init_dates(segments: list[tuple[str, str]] = SEGMENTS, pad_before_days: int = 7) -> list[str]:
    """Return sorted unique ISO init dates covering all SnowBench segments."""
    dates: set[str] = set()
    for start_s, end_s in segments:
        cur = datetime.fromisoformat(start_s).date() - timedelta(days=pad_before_days)
        end = datetime.fromisoformat(end_s).date()
        while cur <= end:
            dates.add(cur.isoformat())
            cur += timedelta(days=1)
    return sorted(dates)


def attach_dynamical_features(
    rows_path: Path,
    gefs_dir: Path,
    hrrr_dir: Path,
    output_path: Path,
) -> dict[str, int]:
    """Attach zero-quota Dynamical.org GEFS 31-member ensemble & HRRR features onto SnowBench rows."""
    gefs_index: dict[tuple[str, str, int, int], dict[str, float | None]] = {}
    gefs_files = sorted(gefs_dir.glob("gefs-????-??-??.json")) if gefs_dir.exists() else []
    for path in gefs_files:
        payload = json.loads(path.read_text())
        for t in payload.get("targets", []):
            day = t["target_date"]
            wh = int(t["window_hours"])
            ld = int(t["lead_days"])
            for st_id, stats in t.get("stations", {}).items():
                gefs_index[(st_id, day, wh, ld)] = stats

    hrrr_index: dict[tuple[str, str, int, int], float | None] = {}
    hrrr_files = sorted(hrrr_dir.glob("hrrr-????-??-??.json")) if hrrr_dir.exists() else []
    for path in hrrr_files:
        payload = json.loads(path.read_text())
        day = payload["target_date"]
        wh = int(payload["window_hours"])
        ld = int(payload["lead_days"])
        for st_id, val in payload.get("hrrr_in", {}).items():
            hrrr_index[(st_id, day, wh, ld)] = val

    out_rows = []
    gefs_attached = 0
    hrrr_attached = 0
    dynamical_promoted = 0

    with rows_path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            st_id = row["station_id"]
            day = row["window_start"][:10]
            wh = int(row["window_hours"])
            cov = row.get("forecast_coverage", "observation_only")

            if cov == "observation_only":
                # Promote observation-only winter rows that have Dynamical.org GEFS/HRRR forecasts!
                added_any = False
                for ld in LEADS:
                    g = gefs_index.get((st_id, day, wh, ld))
                    h = hrrr_index.get((st_id, day, wh, ld))
                    if (g is None or g.get("mean_in") is None) and h is None:
                        continue
                    enriched = dict(row)
                    enriched["lead_days"] = ld
                    enriched["forecast_coverage"] = "dynamical_noaa_public"
                    enriched["source"] = {
                        "observation": "USDA NRCS AWDB SNOTEL",
                        "forecast": "NOAA/NCEP GEFS 31-member & HRRR via dynamical.org",
                        "license": "US Public Domain",
                    }
                    if g and g.get("mean_in") is not None:
                        enriched["predicted_gefs_mean_in"] = g["mean_in"]
                        enriched["predicted_gefs_p50_in"] = g["p50_in"]
                        enriched["gefs_p10_in"] = g["p10_in"]
                        enriched["gefs_p90_in"] = g["p90_in"]
                        enriched["gefs_spread_in"] = g["std_in"]
                        enriched["gefs_iqr_in"] = g["iqr_in"]
                        enriched["gefs_prob_ge3"] = g["prob_ge3"]
                        enriched["gefs_prob_ge6"] = g["prob_ge6"]
                        enriched["gefs_qpf_in"] = g["qpf_in"]
                        enriched["gefs_temp_c"] = g["temp_c"]
                        gefs_attached += 1
                    if h is not None:
                        enriched["predicted_dyn_hrrr_in"] = h
                        hrrr_attached += 1
                    out_rows.append(enriched)
                    dynamical_promoted += 1
                    added_any = True
                if not added_any:
                    out_rows.append(row)
                continue

            ld = int(row.get("lead_days") or 1)
            g = gefs_index.get((st_id, day, wh, ld))
            if g and g.get("mean_in") is not None:
                row["predicted_gefs_mean_in"] = g["mean_in"]
                row["predicted_gefs_p50_in"] = g["p50_in"]
                row["gefs_p10_in"] = g["p10_in"]
                row["gefs_p90_in"] = g["p90_in"]
                row["gefs_spread_in"] = g["std_in"]
                row["gefs_iqr_in"] = g["iqr_in"]
                row["gefs_prob_ge3"] = g["prob_ge3"]
                row["gefs_prob_ge6"] = g["prob_ge6"]
                row["gefs_qpf_in"] = g["qpf_in"]
                row["gefs_temp_c"] = g["temp_c"]
                gefs_attached += 1
            h = hrrr_index.get((st_id, day, wh, ld))
            if h is not None:
                row["predicted_dyn_hrrr_in"] = h
                hrrr_attached += 1
            out_rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as stream:
        for r in out_rows:
            stream.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
    return {
        "rows": len(out_rows),
        "gefs_files": len(gefs_files),
        "hrrr_files": len(hrrr_files),
        "gefs_attached": gefs_attached,
        "hrrr_attached": hrrr_attached,
        "dynamical_promoted": dynamical_promoted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, default=CACHE / "awdb/stations.json")
    parser.add_argument("--gefs-dir", type=Path, default=CACHE / "dynamical_gefs")
    parser.add_argument("--hrrr-dir", type=Path, default=CACHE / "dynamical_hrrr")
    parser.add_argument("--fetch-gefs", action="store_true")
    parser.add_argument("--fetch-hrrr", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--rows", type=Path, default=CACHE / "snowbench-v0.3-om.jsonl")
    parser.add_argument("--output", type=Path, default=CACHE / "snowbench-v0.3-full.jsonl")
    parser.add_argument("--concurrency", type=int, default=48)
    args = parser.parse_args()

    stations = json.loads(args.stations.read_text())
    dates = segment_init_dates(SEGMENTS)
    summary: dict[str, Any] = {}
    if args.fetch_gefs:
        summary["gefs"] = asyncio.run(fetch_gefs_dates(stations, dates, args.gefs_dir, concurrency=args.concurrency))
    if args.fetch_hrrr:
        summary["hrrr"] = asyncio.run(fetch_hrrr_dates(stations, dates, args.hrrr_dir, concurrency=min(36, args.concurrency)))
    if args.merge:
        summary["merge"] = attach_dynamical_features(args.rows, args.gefs_dir, args.hrrr_dir, args.output)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
