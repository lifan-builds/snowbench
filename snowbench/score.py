"""Leakage-safe scoring for SnowBench JSONL rows.

Consumes JSON objects with `observed_snow_in` and one or more `predicted_*`
fields. Missing observations or predictions are omitted from that metric and
never imputed as zero. Thresholds are in inches (3, 6, 12 in).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable

THRESHOLDS = (3.0, 6.0, 12.0)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def regression(observed: Iterable[float], predicted: Iterable[float]) -> dict[str, float | int]:
    pairs = [(float(y), float(p)) for y, p in zip(observed, predicted) if _finite(y) and _finite(p)]
    if not pairs:
        return {"n": 0}
    errors = [p - y for y, p in pairs]
    return {
        "n": len(pairs),
        "mae_in": round(sum(abs(e) for e in errors) / len(errors), 4),
        "rmse_in": round(math.sqrt(sum(e * e for e in errors) / len(errors)), 4),
        "bias_in": round(sum(errors) / len(errors), 4),
    }


def classification(observed: Iterable[float], predicted: Iterable[float], threshold: float) -> dict[str, float | int | None]:
    pairs = [(float(y), float(p)) for y, p in zip(observed, predicted) if _finite(y) and _finite(p)]
    tp = sum(y >= threshold and p >= threshold for y, p in pairs)
    fp = sum(y < threshold and p >= threshold for y, p in pairs)
    fn = sum(y >= threshold and p < threshold for y, p in pairs)
    tn = len(pairs) - tp - fp - fn
    csi_den = tp + fp + fn
    pod_den = tp + fn
    far_den = tp + fp
    return {
        "n": len(pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "csi": round(tp / csi_den, 4) if csi_den else None,
        "pod": round(tp / pod_den, 4) if pod_den else None,
        "far": round(fp / far_den, 4) if far_den else None,
    }


def brier(observed: Iterable[float], predicted: Iterable[float], threshold: float) -> float | None:
    pairs = [(float(y), float(p)) for y, p in zip(observed, predicted) if _finite(y) and _finite(p)]
    if not pairs:
        return None
    return round(sum(((y >= threshold) - (p >= threshold)) ** 2 for y, p in pairs) / len(pairs), 4)


def score_rows(rows: Iterable[dict[str, Any]], prediction_fields: Iterable[str] | None = None) -> dict[str, Any]:
    rows = list(rows)
    if prediction_fields is None:
        fields = sorted({k for row in rows for k in row if k.startswith("predicted_")})
    else:
        fields = list(prediction_fields)
    out: dict[str, Any] = {"schema_version": "snowbench-score-0.1", "rows": len(rows), "models": {}}
    for field in fields:
        pairs = [(row.get("observed_snow_in"), row.get(field)) for row in rows]
        obs, pred = zip(*pairs) if pairs else ((), ())
        item: dict[str, Any] = {"regression": regression(obs, pred), "thresholds": {}}
        for threshold in THRESHOLDS:
            item["thresholds"][str(int(threshold))] = {
                **classification(obs, pred, threshold),
                "brier": brier(obs, pred, threshold),
            }
        out["models"][field.removeprefix("predicted_")] = item
    return out


def grouped_score(rows: Iterable[dict[str, Any]], field: str, group_fields: Iterable[str]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = "|".join(str(row.get(name, "unknown")) for name in group_fields)
        groups[key].append(row)
    return {
        key: score_rows(group, [field])["models"][field.removeprefix("predicted_")]
        for key, group in sorted(groups.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SnowBench JSONL rows")
    parser.add_argument("rows", type=Path)
    parser.add_argument("--field", action="append", dest="fields")
    parser.add_argument("--group-by", nargs="*", default=[])
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    result = score_rows(rows, args.fields)
    if args.group_by and args.fields:
        result["groups"] = {field: grouped_score(rows, field, args.group_by) for field in args.fields}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
