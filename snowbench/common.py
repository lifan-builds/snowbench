"""Shared constants and HTTP helpers for SnowBench v0.1 (public-domain sources only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("SNOWBENCH_CACHE", ROOT / ".cache" / "snowbench"))
DATA = Path(os.environ.get("SNOWBENCH_DATA", ROOT / "data"))
VERSION = "0.1.0"
USER_AGENT = "SnowBench/0.1 (+https://github.com/lifan-builds/snowbench)"
LEADS = (1, 3, 5, 7)


def get_json(url: str, params: dict, timeout: int = 90, retries: int = 4) -> object:
    query = urllib.parse.urlencode(params, doseq=True, safe=",:")
    req = urllib.request.Request(
        f"{url}?{query}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", "replace")[:300]
            if err.code in (408, 429) or err.code >= 500:
                wait = min(60, 5 * (attempt + 1))
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {err.code}: {body}") from err
    raise RuntimeError(f"Exhausted retries for {url}?{query}")
