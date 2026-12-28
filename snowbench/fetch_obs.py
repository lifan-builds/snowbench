"""Download raw USDA NRCS SNOTEL (AWDB REST) hourly observations (US Public Domain)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snowbench.common import CACHE, DATA, get_json

AWDB = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, default=DATA / "stations.json")
    parser.add_argument("--begin", default="2026-12-10")
    parser.add_argument("--end", default="2026-12-27")
    parser.add_argument("--out-dir", type=Path, default=CACHE / "awdb")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stations = json.loads(args.stations.read_text())
    triplets = sorted({s["stationTriplet"] for s in stations})
    meta = get_json(AWDB + "stations", {"stationTriplets": triplets})
    (args.out_dir / "stations.json").write_text(json.dumps(meta, indent=2) + "\n")
    for triplet in triplets:
        path = args.out_dir / f"{triplet.replace(':', '_')}.json"
        if path.exists():
            continue
        data = get_json(
            AWDB + "data",
            {
                "stationTriplets": triplet,
                "elements": "SNWD,WTEQ,TOBS,PREC",
                "duration": "HOURLY",
                "beginDate": args.begin,
                "endDate": args.end,
            },
            timeout=180,
        )
        path.write_text(json.dumps(data))
        print("saved", triplet, flush=True)


if __name__ == "__main__":
    main()
