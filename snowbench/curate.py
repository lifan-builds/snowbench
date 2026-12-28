"""Curate 100% public-domain SnowBench JSONL rows (USDA NRCS SNOTEL + NOAA/NCEP NBM & HRRR).

Missing observations and missing forecast values remain null and are never
imputed as zero. Output ordering is deterministic with SHA-256 provenance.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path

from snowbench.common import CACHE, DATA
from snowbench.groundtruth import build_station_truth, load_raw

NOAA_MODELS = ("nbm", "hrrr")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def curate_noaa_rows(
    stations: list[dict],
    awdb_dir: Path,
    noaa_dir: Path,
    first_day: str | None = None,
    last_day: str | None = None,
) -> list[dict]:
    """Pair QC'd USDA NRCS SNOTEL 24h truth with native NOAA NBM & HRRR ASNOW forecasts."""
    by_day: dict[str, dict[str, tuple[Path, dict]]] = {}
    for model in NOAA_MODELS:
        for path in sorted(noaa_dir.glob(f"{model}-????-??-??.json")):
            day = path.stem.removeprefix(f"{model}-")
            if first_day and day < first_day:
                continue
            if last_day and day > last_day:
                continue
            by_day.setdefault(day, {})[model] = (path, json.loads(path.read_text()))
    if not by_day:
        raise ValueError(f"No NOAA model JSON files found in {noaa_dir}")

    days = sorted(by_day)
    lo_day, hi_day = days[0], days[-1]
    rows: list[dict] = []
    for station in sorted(stations, key=lambda s: s["stationTriplet"]):
        triplet = station["stationTriplet"]
        raw_path = awdb_dir / f"{triplet.replace(':', '_')}.json"
        if not raw_path.exists():
            continue
        raw = load_raw(str(raw_path), float(station.get("dataTimeZone", -8.0)))
        truth = build_station_truth(raw, lo_day, hi_day)
        raw_sha = sha256(raw_path)
        for item in truth.to_dict("records"):
            if int(item["hours"]) != 24 or not item.get("qc_ok"):
                continue
            start_day = item["window_start"]
            day_models = by_day.get(start_day)
            if not day_models:
                continue
            preds: dict[str, float | None] = {}
            init_times: set[str] = set()
            model_hashes: dict[str, str] = {}
            for model in NOAA_MODELS:
                entry = day_models.get(model)
                if not entry:
                    preds[model] = None
                    continue
                m_path, m_data = entry
                val = m_data.get("snow_in", {}).get(triplet)
                if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
                    preds[model] = round(float(val), 3)
                    init_times.add(m_data["init_time"])
                    model_hashes[model] = sha256(m_path)
                else:
                    preds[model] = None
            if all(v is None for v in preds.values()):
                continue
            if len(init_times) != 1:
                raise ValueError(f"Inconsistent NOAA init_times on {start_day}: {sorted(init_times)}")
            init_dt = datetime.fromisoformat(next(iter(init_times)))
            window_start = datetime.fromisoformat(f"{start_day}T13:00:00+00:00")
            target_end_dt = window_start + timedelta(hours=24)
            lead_hours = int((window_start - init_dt).total_seconds() // 3600)
            if lead_hours < 0:
                raise ValueError(f"Non-causal NOAA init {init_dt.isoformat()} for {window_start.isoformat()}")
            temp_f = item.get("tobs_mean_f")
            rows.append(
                {
                    "schema_version": "snowbench-0.1",
                    "station_id": triplet,
                    "station_triplet": triplet,
                    "station_name": station.get("name"),
                    "network": station.get("networkCode", "SNTL"),
                    "country": "US",
                    "region": station.get("stateCode"),
                    "latitude": station.get("latitude"),
                    "longitude": station.get("longitude"),
                    "elevation_m": round(float(station["elevation"]) * 0.3048, 1)
                    if station.get("elevation")
                    else None,
                    "window_start": window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "window_hours": 24,
                    "init_time": init_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "lead_hours": lead_hours,
                    "target_end": target_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "source": {
                        "observation": "USDA NRCS AWDB SNOTEL",
                        "forecast": "NOAA/NCEP Operational S3 (NBM, HRRR)",
                    },
                    "observed_snow_in": round(float(item["snow_in"]), 3),
                    "observed_swe_gain_in": round(float(item["swe_gain_in"]), 3),
                    "observed_temp_f": None if temp_f != temp_f else round(float(temp_f), 1),
                    "predicted_nbm_in": preds["nbm"],
                    "predicted_hrrr_in": preds["hrrr"],
                    "qc_ok": True,
                    "qc_flags": str(item.get("qc_flags") or "").split("|") if item.get("qc_flags") else [],
                    "provenance": {
                        "groundtruth_version": "snowbench-gt-0.1",
                        "awdb_file_sha256": raw_sha,
                        "noaa_file_sha256": model_hashes,
                        "window_rule": "13:00Z boundary",
                        "license": {
                            "observation": "US Public Domain (USDA NRCS)",
                            "forecast": "US Public Domain (NOAA/NCEP)",
                        },
                    },
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, default=DATA / "stations.json")
    parser.add_argument("--awdb-dir", type=Path, default=CACHE / "awdb")
    parser.add_argument("--noaa-dir", type=Path, default=CACHE / "noaa")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-day", default=None)
    parser.add_argument("--last-day", default=None)
    args = parser.parse_args()

    stations = json.loads(args.stations.read_text())
    rows = curate_noaa_rows(stations, args.awdb_dir, args.noaa_dir, args.first_day, args.last_day)
    unique = {(r["station_id"], r["window_start"], r["window_hours"], r["lead_hours"]): r for r in rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for key in sorted(unique):
            stream.write(json.dumps(unique[key], sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps({"schema_version": "snowbench-0.1", "rows": len(unique), "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
