"""Leakage-safe scoring for SnowBench rows.

The scorer consumes JSON objects with ``observed_snow_in`` and one or more
prediction fields. Missing observations or predictions are omitted from that
metric. Rows are never imputed. Classification thresholds are in inches.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

THRESHOLDS = (3.0, 6.0, 12.0)

def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def regression(observed: Iterable[float], predicted: Iterable[float]) -> dict[str, float | int]:
    pairs = [(float(y), float(p)) for y, p in zip(observed, predicted) if _finite(y) and _finite(p)]
    if not pairs:
        return {"n": 0}
    errors = [p - y for y, p in pairs]
    within2 = sum(abs(e) <= 2.0 for e in errors)
    return {
        "n": len(pairs),
        "mae_in": round(sum(abs(e) for e in errors) / len(errors), 4),
        "rmse_in": round(math.sqrt(sum(e * e for e in errors) / len(errors)), 4),
        "bias_in": round(sum(errors) / len(errors), 4),
        "within_2in_pct": round(100.0 * within2 / len(errors), 2),
    }


def big_storm_regression(
    observed: Iterable[float],
    predicted: Iterable[float],
    threshold: float = 6.0,
) -> dict[str, float | int]:
    pairs = [
        (float(y), float(p))
        for y, p in zip(observed, predicted)
        if _finite(y) and _finite(p) and float(y) >= threshold
    ]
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
    f1_den = 2 * tp + fp + fn
    return {
        "n": len(pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "csi": round(tp / csi_den, 4) if csi_den else None,
        "f1": round((2 * tp) / f1_den, 4) if f1_den else None,
        "pod": round(tp / pod_den, 4) if pod_den else None,
        "far": round(fp / far_den, 4) if far_den else None,
    }


def brier(observed: Iterable[float], predicted: Iterable[float], threshold: float) -> float | None:
    # A deterministic threshold prediction is represented by 0/1 probability.
    pairs = [(float(y), float(p)) for y, p in zip(observed, predicted) if _finite(y) and _finite(p)]
    if not pairs:
        return None
    return round(sum(((y >= threshold) - (p >= threshold)) ** 2 for y, p in pairs) / len(pairs), 4)


def paired_bootstrap(
    rows: Iterable[dict[str, Any]],
    baseline_field: str,
    candidate_field: str,
    *,
    obs_field: str = "observed_snow_in",
    cluster_key: str | None = "window_start",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-blocked (by storm date) paired bootstrap comparing candidate minus baseline.

    Negative MAE/RMSE deltas mean the candidate improves over the baseline.
    """
    valid = [
        row
        for row in rows
        if _finite(row.get(obs_field))
        and _finite(row.get(baseline_field))
        and _finite(row.get(candidate_field))
    ]
    if not valid:
        return {"n": 0}

    obs = [float(r[obs_field]) for r in valid]
    base = [float(r[baseline_field]) for r in valid]
    cand = [float(r[candidate_field]) for r in valid]

    def _mae(o: list[float], p: list[float]) -> float:
        return sum(abs(pi - oi) for oi, pi in zip(o, p)) / len(o)

    def _rmse(o: list[float], p: list[float]) -> float:
        return math.sqrt(sum((pi - oi) ** 2 for oi, pi in zip(o, p)) / len(o))

    mae_base = _mae(obs, base)
    mae_cand = _mae(obs, cand)
    rmse_base = _rmse(obs, base)
    rmse_cand = _rmse(obs, cand)
    mae_delta = mae_cand - mae_base
    rmse_delta = rmse_cand - rmse_base

    clusters: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(valid):
        key = str(row.get(cluster_key))[:10] if cluster_key and row.get(cluster_key) is not None else str(idx)
        clusters[key].append(idx)
    cluster_ids = sorted(clusters)
    n_clusters = len(cluster_ids)

    abs_diff = [abs(cand[i] - obs[i]) - abs(base[i] - obs[i]) for i in range(len(valid))]
    sq_base = [(base[i] - obs[i]) ** 2 for i in range(len(valid))]
    sq_cand = [(cand[i] - obs[i]) ** 2 for i in range(len(valid))]

    cluster_stats = [
        (
            len(clusters[cid]),
            sum(abs_diff[i] for i in clusters[cid]),
            sum(sq_base[i] for i in clusters[cid]),
            sum(sq_cand[i] for i in clusters[cid]),
        )
        for cid in cluster_ids
    ]

    rng = random.Random(seed)
    mae_boots: list[float] = []
    rmse_boots: list[float] = []
    for _ in range(n_boot):
        total_n = 0
        total_ad = 0.0
        total_sb = 0.0
        total_sc = 0.0
        for _ in range(n_clusters):
            cn, ad, sb, sc = cluster_stats[rng.randrange(n_clusters)]
            total_n += cn
            total_ad += ad
            total_sb += sb
            total_sc += sc
        mae_boots.append(total_ad / total_n)
        rmse_boots.append(math.sqrt(total_sc / total_n) - math.sqrt(total_sb / total_n))

    mae_boots.sort()
    rmse_boots.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))

    def _p_two_sided(samples: list[float]) -> float:
        pos = sum(1 for x in samples if x >= 0.0)
        neg = sum(1 for x in samples if x <= 0.0)
        return round(min(1.0, 2.0 * min(pos, neg) / len(samples)), 4)

    return {
        "n": len(valid),
        "clusters": n_clusters,
        "n_boot": n_boot,
        "baseline_mae_in": round(mae_base, 4),
        "candidate_mae_in": round(mae_cand, 4),
        "mae_delta_in": round(mae_delta, 4),
        "mae_ci95_in": [round(mae_boots[lo_idx], 4), round(mae_boots[hi_idx], 4)],
        "mae_p_value": _p_two_sided(mae_boots),
        "baseline_rmse_in": round(rmse_base, 4),
        "candidate_rmse_in": round(rmse_cand, 4),
        "rmse_delta_in": round(rmse_delta, 4),
        "rmse_ci95_in": [round(rmse_boots[lo_idx], 4), round(rmse_boots[hi_idx], 4)],
        "rmse_p_value": _p_two_sided(rmse_boots),
    }


def score_rows(rows: Iterable[dict[str, Any]], prediction_fields: Iterable[str] | None = None) -> dict[str, Any]:
    rows = list(rows)
    if prediction_fields is None:
        fields = sorted({k for row in rows for k in row if k.startswith("predicted_")})
    else:
        fields = list(prediction_fields)
    out: dict[str, Any] = {"schema_version": "snowbench-score-0.2", "rows": len(rows), "models": {}}
    for field in fields:
        pairs = [(row.get("observed_snow_in"), row.get(field)) for row in rows]
        obs, pred = zip(*pairs) if pairs else ((), ())
        item: dict[str, Any] = {
            "regression": regression(obs, pred),
            "big_storm_6in": big_storm_regression(obs, pred, 6.0),
            "thresholds": {},
        }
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
    return {key: score_rows(group, [field])["models"][field.removeprefix("predicted_")] for key, group in sorted(groups.items())}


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
