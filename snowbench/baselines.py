"""Strict chronological, leak-free public-domain baselines for SnowBench v0.3.

Every forecast row is evaluated strictly BEFORE its observation enters fitting
history (enforced via a min-heap keyed on ``target_end <= init_time``).
Only 100% US Public Domain forecast columns (NOAA GEFS 31-member via
Dynamical.org Zarr v3, NOAA AWS S3 NBM/HRRR, and Dynamical.org HRRR) are used.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import heapq
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .score import big_storm_regression, brier, classification, paired_bootstrap, regression

PUBLIC_DET_KEYS = (
    "predicted_nbm_in",
    "predicted_hrrr_in",
    "predicted_dyn_hrrr_in",
)
RIDGE_ALPHA = 15.0


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(float(v))


def _parse_iso(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _row_times(row: dict[str, Any]) -> tuple[datetime, datetime, datetime]:
    window_start = _parse_iso(str(row["window_start"]))
    window_hours = int(row["window_hours"])
    target_end = (
        _parse_iso(str(row["target_end"]))
        if row.get("target_end")
        else window_start + timedelta(hours=window_hours)
    )
    if row.get("init_time"):
        init_time = _parse_iso(str(row["init_time"]))
    elif _finite(row.get("lead_days")):
        init_time = window_start - timedelta(days=int(row["lead_days"]))
    else:
        init_time = window_start
    return init_time, window_start, target_end


def tier(row: dict[str, Any]) -> str:
    flags = set(row.get("qc_flags") or [])
    if not flags:
        return "gold"
    if not {"missing_boundary", "slr_implausible"}.intersection(flags):
        return "silver"
    return "bronze"


def evaluate_causal_baselines(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run strict heap-causal walk-forward evaluation on public-domain SnowBench rows."""
    keyed = [(*_row_times(r), r) for r in rows]
    keyed.sort(key=lambda t: (t[0], t[1], str(t[3]["station_id"]), int(t[3]["window_hours"])))

    st_det: dict[tuple[str, int, str], list] = defaultdict(
        lambda: [np.zeros((8, 8), dtype=np.float64), np.zeros(8, dtype=np.float64), 0, None]
    )
    st_ens: dict[tuple[str, int, str], list] = defaultdict(
        lambda: [np.zeros((13, 13), dtype=np.float64), np.zeros(13, dtype=np.float64), 0, None]
    )

    out: list[dict[str, Any]] = []
    pending: list[tuple[datetime, int, tuple[str, int, str], np.ndarray, np.ndarray, float, bool]] = []
    seq = 0

    for init_time, _window_start, target_end, row in keyed:
        # Strict causality: only targets finished at or before this init_time enter history.
        while pending and pending[0][0] <= init_time:
            _end, _s, pkey, f_det, f_ens, y_t, is_wet = heapq.heappop(pending)
            if is_wet:
                sd = st_det[pkey]
                sd[0] += np.outer(f_det, f_det)
                sd[1] += f_det * y_t
                sd[2] += 1
                sd[3] = None
                se = st_ens[pkey]
                se[0] += np.outer(f_ens, f_ens)
                se[1] += f_ens * y_t
                se[2] += 1
                se[3] = None

        native_nbm = float(row["predicted_nbm_in"]) if _finite(row.get("predicted_nbm_in")) else None
        native_hrrr = (
            float(row["predicted_hrrr_in"])
            if _finite(row.get("predicted_hrrr_in"))
            else (float(row["predicted_dyn_hrrr_in"]) if _finite(row.get("predicted_dyn_hrrr_in")) else None)
        )
        det_vals = [float(row[k]) for k in PUBLIC_DET_KEYS if _finite(row.get(k))]
        gefs_mean = (
            float(row["predicted_gefs_mean_in"]) if _finite(row.get("predicted_gefs_mean_in")) else None
        )
        gefs_p50 = (
            float(row["predicted_gefs_p50_in"]) if _finite(row.get("predicted_gefs_p50_in")) else None
        )
        gefs_std = float(row["gefs_spread_in"]) if _finite(row.get("gefs_spread_in")) else 0.0
        gefs_iqr = float(row["gefs_iqr_in"]) if _finite(row.get("gefs_iqr_in")) else 0.0
        gefs_prob6 = float(row["gefs_prob_ge6"]) if _finite(row.get("gefs_prob_ge6")) else 0.0

        values = det_vals if det_vals else ([gefs_mean] if gefs_mean is not None else [])
        base = native_nbm if native_nbm is not None else (float(np.median(values)) if values else None)
        if base is None:
            continue

        key = (
            str(row.get("region", "unknown")),
            int(row["window_hours"]),
            str(row.get("forecast_coverage", "unknown")),
        )
        if native_nbm is not None and native_hrrr is not None:
            blend = 0.65 * native_nbm + 0.35 * native_hrrr
        elif len(det_vals) >= 2:
            blend = float(np.median(det_vals))
        else:
            blend = base

        lo = max(0.0, min(values) if values else blend)
        med = max(0.0, float(np.median(values)) if values else blend)
        hi = max(0.0, max(values) if values else blend)
        elev = float(row.get("elevation_m") or 0.0) / 3000.0
        lead = float(row.get("lead_days") or 1.0) / 7.0
        nbm_f = max(0.0, native_nbm if native_nbm is not None else blend)
        hrrr_f = max(0.0, native_hrrr if native_hrrr is not None else blend)
        gm = max(0.0, gefs_mean if gefs_mean is not None else med)
        gp50 = max(0.0, gefs_p50 if gefs_p50 is not None else gm)
        s_med = math.sqrt(med)

        f_det = np.array(
            [
                math.sqrt(nbm_f),
                math.sqrt(hrrr_f),
                math.sqrt(lo),
                s_med,
                math.sqrt(hi),
                math.sqrt(max(0.0, hi - lo)),
                s_med * elev,
                s_med * lead,
            ],
            dtype=np.float64,
        )
        f_ens = np.array(
            [
                math.sqrt(nbm_f),
                math.sqrt(hrrr_f),
                math.sqrt(lo),
                s_med,
                math.sqrt(hi),
                math.sqrt(max(0.0, hi - lo)),
                s_med * elev,
                s_med * lead,
                math.sqrt(gm),
                math.sqrt(gp50),
                math.sqrt(max(0.0, gefs_std)),
                math.sqrt(max(0.0, gefs_iqr)),
                gefs_prob6 * max(s_med, math.sqrt(gm)),
            ],
            dtype=np.float64,
        )
        is_wet = hi > 0.05

        if not is_wet:
            stack = 0.0
            causal_ridge = 0.0
        else:
            sd = st_det[key]
            if sd[2] >= 30:
                if sd[3] is None:
                    sd[3] = np.linalg.solve(sd[0] + RIDGE_ALPHA * np.eye(8), sd[1])
                yh = max(0.0, float(f_det @ sd[3]))
                stack = min(36.0, yh * yh)
            else:
                stack = max(0.0, blend)

            if gefs_mean is not None:
                se = st_ens[key]
                if se[2] >= 30:
                    if se[3] is None:
                        se[3] = np.linalg.solve(se[0] + RIDGE_ALPHA * np.eye(13), se[1])
                    yh = max(0.0, float(f_ens @ se[3]))
                    causal_ridge = min(36.0, yh * yh)
                else:
                    causal_ridge = stack
            else:
                causal_ridge = stack

        item = dict(row)
        item["quality_tier"] = row.get("quality_tier") or tier(row)
        item["predicted_baseline_in"] = round(max(0.0, base), 4)
        item["predicted_stack_in"] = round(stack, 4)
        item["predicted_causal_ridge_in"] = round(causal_ridge, 4)
        out.append(item)

        if _finite(row.get("observed_snow_in")):
            obs = max(0.0, float(row["observed_snow_in"]))
            seq += 1
            heapq.heappush(pending, (target_end, seq, key, f_det, f_ens, math.sqrt(obs), is_wet))

    return out


def summarize_dataset(rows: list[dict[str, Any]], n_boot: int = 2000) -> dict[str, Any]:
    """Compute full public-domain benchmark summary and paired bootstrap tests."""
    evaluated = evaluate_causal_baselines(rows)
    obs = [r.get("observed_snow_in") for r in evaluated]
    fields = {
        "gefs_31m_mean_raw": "predicted_gefs_mean_in",
        "gefs_31m_median_raw": "predicted_gefs_p50_in",
        "noaa_nbm_gefs_baseline": "predicted_baseline_in",
        "causal_sqrt_ridge_public": "predicted_causal_ridge_in",
    }
    overall = {}
    for name, field in fields.items():
        pr = [r.get(field) for r in evaluated]
        overall[name] = {
            "regression": regression(obs, pr),
            "big_storm_6in": big_storm_regression(obs, pr, 6.0),
            "classification_3in": classification(obs, pr, 3.0),
            "classification_6in": classification(obs, pr, 6.0),
            "brier_6in": brier(obs, pr, 6.0),
        }
    return {
        "schema_version": "snowbench-leaderboard-0.3-public-domain",
        "stations": len({r["station_id"] for r in evaluated}),
        "total_forecast_rows": len(evaluated),
        "scored_rows": sum(1 for y in obs if _finite(y)),
        "overall": overall,
        "paired_bootstrap_vs_gefs_mean": paired_bootstrap(
            evaluated, "predicted_gefs_mean_in", "predicted_causal_ridge_in", n_boot=n_boot, seed=42
        ),
        "paired_bootstrap_vs_gefs_median": paired_bootstrap(
            evaluated, "predicted_gefs_p50_in", "predicted_causal_ridge_in", n_boot=n_boot, seed=42
        ),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
