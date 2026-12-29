"""Shared constants and HTTP helpers for the SnowBench public-domain pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("SNOWBENCH_CACHE", ROOT / ".cache" / "snowbench"))
OUT = Path(os.environ.get("SNOWBENCH_OUT", ROOT / "data"))
VERSION = "0.3.0"
USER_AGENT = "SnowBench/0.3 (+https://github.com/lifan-builds/snowbench)"

# Multi-season Northern Hemisphere winter evaluation windows (inclusive UTC dates).
SEGMENTS = [
    ("2024-11-01", "2025-04-30"),
    ("2025-11-01", "2026-04-30"),
    ("2026-10-15", "2026-12-27"),
]

LEADS = (1, 3, 5, 7)
WINDOWS = (24, 48, 72)


def get_json(url: str, params: dict, timeout: int = 90, retries: int = 5) -> object:
    query = urllib.parse.urlencode(params, doseq=True, safe=",:")
    req = urllib.request.Request(
        f"{url}?{query}", headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf8", "replace")[:300]
            if err.code == 429 or err.code >= 500:
                wait = 30 if err.code == 429 else 4 * (attempt + 1)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {err.code}: {body}") from err
    raise RuntimeError(f"Exhausted retries for {url}?{query}")
