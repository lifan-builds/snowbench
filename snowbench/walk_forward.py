"""Strict chronological walk-forward evaluator for SnowBench JSONL rows.

Rows are sorted by `window_start`. A prediction for `window_start` may use ONLY
residuals from prior rows whose `target_end <= window_start`, guaranteeing zero
temporal or cross-station leakage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from snowbench.score import classification, regression


def run(
    rows: list[dict[str, Any]],
    baseline_field: str = "predicted_nbm_in",
    min_history: int = 20,
) -> dict[str, Any]:
    valid = [
        r
        for r in rows
        if isinstance(r.get("observed_snow_in"), (int, float))
        and isinstance(r.get(baseline_field), (int, float))
    ]
    ordered = sorted(
        valid,
        key=lambda r: (
            r["window_start"],
            int(r["lead_hours"]),
            int(r["window_hours"]),
            r["station_id"],
        ),
    )
    pending_updates: list[tuple[str, tuple[str, int, int], float]] = []
    history: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    evaluated = []

    for row in ordered:
        ws = row["window_start"]
        # Flush only observations whose target window ended before this window starts.
        still_pending = []
        for target_end, key, residual in pending_updates:
            if target_end <= ws:
                history[key].append(residual)
            else:
                still_pending.append((target_end, key, residual))
        pending_updates = still_pending

        baseline = float(row[baseline_field])
        key = (str(row.get("region") or "unknown"), int(row["lead_hours"]), int(row["window_hours"]))
        prior = history[key]
        correction = sum(prior) / len(prior) if len(prior) >= min_history else 0.0
        corrected = max(0.0, baseline + max(-0.3 * baseline, min(0.3 * baseline, correction)))
        evaluated.append(
            {
                **row,
                "predicted_walk_forward_in": corrected,
                "prior_n": len(prior),
                "prior_bias_in": round(correction, 4),
            }
        )
        pending_updates.append((row["target_end"], key, float(row["observed_snow_in"]) - baseline))

    result: dict[str, Any] = {
        "schema_version": "snowbench-walk-forward-0.1",
        "baseline_field": baseline_field,
        "rows": len(evaluated),
        "min_history": min_history,
        "models": {},
    }
    for field in (baseline_field, "predicted_walk_forward_in"):
        obs = [r["observed_snow_in"] for r in evaluated]
        pred = [r[field] for r in evaluated]
        result["models"][field.removeprefix("predicted_")] = {
            "regression": regression(obs, pred),
            "thresholds": {str(int(t)): classification(obs, pred, t) for t in (3.0, 6.0, 12.0)},
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--baseline-field", default="predicted_nbm_in")
    parser.add_argument("--min-history", type=int, default=20)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    print(json.dumps(run(rows, baseline_field=args.baseline_field, min_history=args.min_history), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
